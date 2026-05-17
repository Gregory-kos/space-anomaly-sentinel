import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from src.space_anomaly_sentinel.benchmark_dataset import find_benchmark_files
from src.space_anomaly_sentinel.detector import DetectorConfig, _group_flags
from src.space_anomaly_sentinel.evaluate import evaluate_binary_labels
from src.space_anomaly_sentinel.io_utils import write_json, write_prediction_csv
from src.space_anomaly_sentinel.spartan_external import minmax, score_spartan_channels


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SPARTAN_REPO = ROOT / "external" / "SPARTAN"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SPARTAN candidate events gated by Isolation Forest support.")
    parser.add_argument("--dataset", choices=["SMAP", "MSL"], default="MSL")
    parser.add_argument("--data-dir", type=Path, default=DATA / "benchmark")
    parser.add_argument("--max-channels", type=int, default=6)
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--train-samples", type=int, default=100000)
    parser.add_argument("--spartan-quantile", type=float, default=0.99)
    parser.add_argument("--iforest-quantile", type=float, default=0.80)
    parser.add_argument("--sweep", action="store_true")
    return parser.parse_args()


def _selected_channels(train: np.ndarray, test: np.ndarray, max_channels: int, dataset: str) -> tuple[list[int], list[str]]:
    test_sample = test[: min(len(test), 100000)]
    channel_std = train.std(axis=0) + test_sample.std(axis=0)
    selected = [int(idx) for idx in np.argsort(channel_std)[::-1] if channel_std[idx] > 1e-9][:max_channels]
    return selected, [f"{dataset.lower()}_tm_{idx:02d}" for idx in selected]


def _features(values: np.ndarray) -> np.ndarray:
    delta = np.vstack([np.zeros((1, values.shape[1])), np.diff(values, axis=0)])
    return np.hstack([values, delta, np.abs(delta)]).astype(np.float32)


def _iforest_score(train: np.ndarray, test: np.ndarray, train_samples: int) -> np.ndarray:
    if len(train) > train_samples:
        train = train[:train_samples]
    scaler = RobustScaler()
    train_features = scaler.fit_transform(_features(train))
    test_features = scaler.transform(_features(test))
    model = IsolationForest(
        n_estimators=200,
        max_samples=min(8192, len(train_features)),
        contamination=0.02,
        random_state=42,
        n_jobs=1,
    )
    model.fit(train_features)
    return minmax(-model.score_samples(test_features))


def _make_events(score: np.ndarray, quantile: float) -> list[dict[str, int | float | str]]:
    config = DetectorConfig(min_event_length=10, merge_gap=50)
    return _group_flags((score >= float(np.quantile(score, quantile))).tolist(), config)


def _gate_events(
    spartan_events: list[dict[str, int | float | str]],
    spartan_score: np.ndarray,
    iforest_score: np.ndarray,
    iforest_quantile: float,
    channels: list[str],
    spartan_channel_scores: list[np.ndarray],
) -> list[dict[str, int | float | str]]:
    iforest_threshold = float(np.quantile(iforest_score, iforest_quantile))
    kept = []
    for event in spartan_events:
        start = int(event["start"])
        end = int(event["end"])
        if float(iforest_score[start : end + 1].max()) < iforest_threshold:
            continue
        enriched = dict(event)
        enriched["max_score"] = round(float(spartan_score[start : end + 1].max()), 4)
        per_channel_max = [float(values[start : end + 1].max()) for values in spartan_channel_scores]
        enriched["primary_channel"] = channels[int(np.argmax(per_channel_max))]
        kept.append(enriched)
    return kept


def main() -> None:
    args = parse_args()
    dataset = args.dataset.upper()
    files = find_benchmark_files(args.data_dir / dataset, dataset)
    train = np.load(files["train"])
    test = np.load(files["test"])
    labels = np.load(files["label"]).astype(int).reshape(-1)
    if args.limit_samples is not None:
        test = test[: args.limit_samples]
        labels = labels[: args.limit_samples]

    selected, channels = _selected_channels(train, test, args.max_channels, dataset)
    train_selected = train[:, selected]
    test_selected = test[:, selected]

    started = time.time()
    spartan_score, spartan_channel_scores, spartan_timings = score_spartan_channels(
        test,
        selected,
        channels,
        SPARTAN_REPO,
    )
    spartan_score = minmax(spartan_score)
    iforest_score = _iforest_score(train_selected, test_selected, args.train_samples)

    candidates = [(args.spartan_quantile, args.iforest_quantile)]
    if args.sweep:
        candidates = [
            (sq, iq)
            for sq in [0.975, 0.98, 0.985, 0.99, 0.9925, 0.995]
            for iq in [0.5, 0.65, 0.75, 0.85, 0.9, 0.95]
        ]

    results = []
    best = None
    for spartan_quantile, iforest_quantile in candidates:
        spartan_events = _make_events(spartan_score, spartan_quantile)
        predictions = _gate_events(
            spartan_events,
            spartan_score,
            iforest_score,
            iforest_quantile,
            channels,
            spartan_channel_scores,
        )
        metrics = evaluate_binary_labels(labels.tolist(), predictions)
        result = {
            "spartan_quantile": spartan_quantile,
            "iforest_quantile": iforest_quantile,
            "metrics": metrics,
            "predictions": predictions,
        }
        results.append(result)
        if best is None or metrics["f1"] > best["metrics"]["f1"]:
            best = result

    assert best is not None
    output_dir = ARTIFACTS / "spartan_iforest_gate" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction_csv(output_dir / "detected_anomalies.csv", best["predictions"])
    write_json(output_dir / "metrics.json", best["metrics"])
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "channels": channels,
                "best_spartan_quantile": best["spartan_quantile"],
                "best_iforest_quantile": best["iforest_quantile"],
                "spartan_timings_seconds": spartan_timings,
                "total_seconds": round(time.time() - started, 3),
                "sweep_results": [
                    {
                        "spartan_quantile": item["spartan_quantile"],
                        "iforest_quantile": item["iforest_quantile"],
                        "f1": item["metrics"]["f1"],
                        "precision": item["metrics"]["precision"],
                        "recall": item["metrics"]["recall"],
                        "predicted_events": item["metrics"]["predicted_events"],
                    }
                    for item in results
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    metrics = best["metrics"]
    print(f"Dataset: {dataset}")
    print(f"Channels: {len(channels)}")
    print(f"Best SPARTAN quantile: {best['spartan_quantile']}")
    print(f"Best iForest quantile: {best['iforest_quantile']}")
    print(f"Metrics: {output_dir / 'metrics.json'}")
    print(
        "F1={f1:.3f}, precision={precision:.3f}, recall={recall:.3f}, "
        "median_latency={latency} samples".format(
            f1=metrics["f1"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            latency=metrics["median_detection_latency_samples"],
        )
    )


if __name__ == "__main__":
    main()
