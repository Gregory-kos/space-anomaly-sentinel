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
    parser = argparse.ArgumentParser(description="Run SPARTAN + Isolation Forest ensemble benchmark.")
    parser.add_argument("--dataset", choices=["SMAP", "MSL"], default="MSL")
    parser.add_argument("--data-dir", type=Path, default=DATA / "benchmark")
    parser.add_argument("--max-channels", type=int, default=6)
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--train-samples", type=int, default=100000)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--word-length", type=int, default=8)
    parser.add_argument("--alphabet-size", type=int, default=4)
    parser.add_argument("--neighbors", type=int, default=50)
    parser.add_argument("--estimators", type=int, default=200)
    parser.add_argument("--max-iforest-samples", type=int, default=8192)
    parser.add_argument("--contamination", type=float, default=0.02)
    parser.add_argument("--spartan-weight", type=float, default=0.7)
    parser.add_argument("--threshold-quantile", type=float, default=0.99)
    parser.add_argument("--merge-gap", type=int, default=50)
    parser.add_argument("--min-event-length", type=int, default=10)
    parser.add_argument("--sweep", action="store_true")
    return parser.parse_args()


def _selected_channels(train: np.ndarray, test: np.ndarray, max_channels: int, dataset: str) -> tuple[list[int], list[str]]:
    test_sample = test[: min(len(test), 100000)]
    channel_std = train.std(axis=0) + test_sample.std(axis=0)
    selected = [int(idx) for idx in np.argsort(channel_std)[::-1] if channel_std[idx] > 1e-9][:max_channels]
    return selected, [f"{dataset.lower()}_tm_{idx:02d}" for idx in selected]


def _feature_matrix(values: np.ndarray) -> np.ndarray:
    delta = np.vstack([np.zeros((1, values.shape[1])), np.diff(values, axis=0)])
    abs_delta = np.abs(delta)
    return np.hstack([values, delta, abs_delta]).astype(np.float32)


def _iforest_score(
    train: np.ndarray,
    test: np.ndarray,
    train_samples: int,
    estimators: int,
    max_samples: int,
    contamination: float,
) -> np.ndarray:
    if train_samples and len(train) > train_samples:
        train = train[:train_samples]

    scaler = RobustScaler()
    train_features = scaler.fit_transform(_feature_matrix(train))
    test_features = scaler.transform(_feature_matrix(test))

    model = IsolationForest(
        n_estimators=estimators,
        max_samples=min(max_samples, len(train_features)),
        contamination=contamination,
        random_state=42,
        n_jobs=1,
    )
    model.fit(train_features)
    return minmax(-model.score_samples(test_features))


def _events_from_score(
    score: np.ndarray,
    threshold_quantile: float,
    config: DetectorConfig,
    channels: list[str],
    spartan_channel_scores: list[np.ndarray],
) -> list[dict[str, int | float | str]]:
    threshold = float(np.quantile(score, threshold_quantile))
    events = _group_flags((score >= threshold).tolist(), config)
    for event in events:
        start = int(event["start"])
        end = int(event["end"])
        event["max_score"] = round(float(score[start : end + 1].max()), 4)
        per_channel_max = [float(values[start : end + 1].max()) for values in spartan_channel_scores]
        event["primary_channel"] = channels[int(np.argmax(per_channel_max))]
    return events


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

    selected_indices, channels = _selected_channels(train, test, args.max_channels, dataset)
    train_selected = train[:, selected_indices]
    test_selected = test[:, selected_indices]

    started = time.time()
    spartan_score, spartan_channel_scores, spartan_timings = score_spartan_channels(
        test,
        selected_indices,
        channels,
        SPARTAN_REPO,
        window_size=args.window_size,
        word_length=args.word_length,
        alphabet_size=args.alphabet_size,
        neighbors=args.neighbors,
    )
    spartan_score = minmax(spartan_score)
    iforest_score = _iforest_score(
        train_selected,
        test_selected,
        args.train_samples,
        args.estimators,
        args.max_iforest_samples,
        args.contamination,
    )

    candidates = [(args.spartan_weight, args.threshold_quantile)]
    if args.sweep:
        candidates = [
            (weight, quantile)
            for weight in [0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 1.0]
            for quantile in [0.975, 0.98, 0.985, 0.99, 0.9925, 0.995]
        ]

    config = DetectorConfig(min_event_length=args.min_event_length, merge_gap=args.merge_gap)
    results = []
    best = None
    for spartan_weight, quantile in candidates:
        score = spartan_weight * spartan_score + (1.0 - spartan_weight) * iforest_score
        predictions = _events_from_score(score, quantile, config, channels, spartan_channel_scores)
        metrics = evaluate_binary_labels(labels.tolist(), predictions)
        result = {
            "spartan_weight": spartan_weight,
            "threshold_quantile": quantile,
            "metrics": metrics,
            "predictions": predictions,
        }
        results.append(result)
        if best is None or metrics["f1"] > best["metrics"]["f1"]:
            best = result

    assert best is not None
    output_dir = ARTIFACTS / "spartan_iforest" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction_csv(output_dir / "detected_anomalies.csv", best["predictions"])
    write_json(output_dir / "metrics.json", best["metrics"])
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "channels": channels,
                "limit_samples": args.limit_samples,
                "train_samples": min(args.train_samples, len(train_selected)),
                "best_spartan_weight": best["spartan_weight"],
                "best_threshold_quantile": best["threshold_quantile"],
                "spartan_timings_seconds": spartan_timings,
                "total_seconds": round(time.time() - started, 3),
                "sweep_results": [
                    {
                        "spartan_weight": item["spartan_weight"],
                        "threshold_quantile": item["threshold_quantile"],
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
    print(f"Best SPARTAN weight: {best['spartan_weight']}")
    print(f"Best threshold quantile: {best['threshold_quantile']}")
    print(f"Predictions: {output_dir / 'detected_anomalies.csv'}")
    print(f"Metrics: {output_dir / 'metrics.json'}")
    print(f"Config: {output_dir / 'run_config.json'}")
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
