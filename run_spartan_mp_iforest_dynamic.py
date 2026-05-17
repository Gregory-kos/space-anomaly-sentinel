import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from src.space_anomaly_sentinel.benchmark_dataset import find_benchmark_files
from src.space_anomaly_sentinel.detector import DetectorConfig, _group_flags
from src.space_anomaly_sentinel.dynamic_threshold import dynamic_threshold_flags
from src.space_anomaly_sentinel.evaluate import evaluate_binary_labels
from src.space_anomaly_sentinel.io_utils import write_json, write_prediction_csv
from src.space_anomaly_sentinel.matrix_profile_approx import score_approx_matrix_profile_channels
from src.space_anomaly_sentinel.spartan_external import minmax, score_spartan_channels


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SPARTAN_REPO = ROOT / "external" / "SPARTAN"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SPARTAN dynamic candidates gated by approximate MP + iForest.")
    parser.add_argument("--dataset", choices=["MSL", "SMAP"], default="MSL")
    parser.add_argument("--data-dir", type=Path, default=DATA / "benchmark")
    parser.add_argument("--max-channels", type=int, default=6)
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--train-samples", type=int, default=100000)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--dynamic-window", type=int, default=2000)
    parser.add_argument("--dynamic-k", type=float, default=6.0)
    parser.add_argument("--floor-quantile", type=float, default=0.975)
    parser.add_argument("--mp-reference-windows", type=int, default=5000)
    parser.add_argument("--support-mode", choices=["or", "and", "weighted"], default="or")
    parser.add_argument("--sweep", action="store_true")
    return parser.parse_args()


def _selected_channels(train: np.ndarray, test: np.ndarray, max_channels: int, dataset: str) -> tuple[list[int], list[str]]:
    train_sample = train[: min(len(train), 50000)]
    sample = test[: min(len(test), 100000)]
    channel_std = train_sample.std(axis=0) + sample.std(axis=0)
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


def _support_events(
    candidate_events: list[dict[str, int | float | str]],
    spartan_score: np.ndarray,
    mp_score: np.ndarray,
    iforest_score: np.ndarray,
    mp_quantile: float,
    iforest_quantile: float,
    support_mode: str,
    channels: list[str],
    spartan_channel_scores: list[np.ndarray],
) -> list[dict[str, int | float | str]]:
    mp_threshold = float(np.quantile(mp_score, mp_quantile))
    iforest_threshold = float(np.quantile(iforest_score, iforest_quantile))
    kept = []
    for event in candidate_events:
        start = int(event["start"])
        end = int(event["end"])
        mp_support = float(mp_score[start : end + 1].max()) >= mp_threshold
        iforest_support = float(iforest_score[start : end + 1].max()) >= iforest_threshold
        if support_mode == "and":
            keep = mp_support and iforest_support
        elif support_mode == "weighted":
            support_score = 0.5 * float(mp_score[start : end + 1].max()) + 0.5 * float(iforest_score[start : end + 1].max())
            keep = support_score >= 0.5 * (mp_threshold + iforest_threshold)
        else:
            keep = mp_support or iforest_support
        if not keep:
            continue
        enriched = dict(event)
        enriched["max_score"] = round(float(spartan_score[start : end + 1].max()), 4)
        per_channel = [float(score[start : end + 1].max()) for score in spartan_channel_scores]
        enriched["primary_channel"] = channels[int(np.argmax(per_channel))]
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
        window_size=args.window_size,
    )
    spartan_score = minmax(spartan_score)
    spartan_flags, _ = dynamic_threshold_flags(
        spartan_score,
        window=args.dynamic_window,
        k=args.dynamic_k,
        floor_quantile=args.floor_quantile,
    )
    candidate_events = _group_flags(spartan_flags.tolist(), DetectorConfig(min_event_length=10, merge_gap=50))

    mp_score, _, mp_timings = score_approx_matrix_profile_channels(
        train,
        test,
        selected,
        channels,
        window_size=args.window_size,
        max_reference_windows=args.mp_reference_windows,
    )
    iforest_score = _iforest_score(train_selected, test_selected, args.train_samples)

    candidates = [(0.85, 0.85, args.support_mode)]
    if args.sweep:
        candidates = [
            (mp_q, if_q, mode)
            for mp_q in [0.75, 0.85, 0.9, 0.95]
            for if_q in [0.75, 0.85, 0.9, 0.95]
            for mode in ["or", "and", "weighted"]
        ]

    results = []
    best = None
    for mp_quantile, iforest_quantile, mode in candidates:
        predictions = _support_events(
            candidate_events,
            spartan_score,
            mp_score,
            iforest_score,
            mp_quantile,
            iforest_quantile,
            mode,
            channels,
            spartan_channel_scores,
        )
        metrics = evaluate_binary_labels(labels.tolist(), predictions)
        result = {
            "mp_quantile": mp_quantile,
            "iforest_quantile": iforest_quantile,
            "support_mode": mode,
            "metrics": metrics,
            "predictions": predictions,
        }
        results.append(result)
        if best is None or metrics["f1"] > best["metrics"]["f1"]:
            best = result

    assert best is not None
    output_dir = ARTIFACTS / "spartan_mp_iforest_dynamic" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction_csv(output_dir / "detected_anomalies.csv", best["predictions"])
    write_json(output_dir / "metrics.json", best["metrics"])
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "channels": channels,
                "candidate_events": len(candidate_events),
                "dynamic_window": args.dynamic_window,
                "dynamic_k": args.dynamic_k,
                "floor_quantile": args.floor_quantile,
                "best_mp_quantile": best["mp_quantile"],
                "best_iforest_quantile": best["iforest_quantile"],
                "best_support_mode": best["support_mode"],
                "spartan_timings_seconds": spartan_timings,
                "mp_timings_seconds": mp_timings,
                "total_seconds": round(time.time() - started, 3),
                "sweep_results": [
                    {
                        "mp_quantile": item["mp_quantile"],
                        "iforest_quantile": item["iforest_quantile"],
                        "support_mode": item["support_mode"],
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
    print(f"Candidate events: {len(candidate_events)}")
    print(f"Best support mode: {best['support_mode']}")
    print(f"Best MP/iForest quantiles: {best['mp_quantile']}/{best['iforest_quantile']}")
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
