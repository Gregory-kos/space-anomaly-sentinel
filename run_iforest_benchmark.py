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
from src.space_anomaly_sentinel.spartan_external import minmax


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Isolation Forest anomaly benchmark.")
    parser.add_argument("--dataset", choices=["SMAP", "MSL"], default="MSL")
    parser.add_argument("--data-dir", type=Path, default=DATA / "benchmark")
    parser.add_argument("--max-channels", type=int, default=20)
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--train-samples", type=int, default=100000)
    parser.add_argument("--estimators", type=int, default=200)
    parser.add_argument("--max-samples", type=int, default=8192)
    parser.add_argument("--contamination", type=float, default=0.02)
    parser.add_argument("--threshold-quantile", type=float, default=0.985)
    parser.add_argument("--merge-gap", type=int, default=50)
    parser.add_argument("--min-event-length", type=int, default=10)
    parser.add_argument("--sweep", action="store_true")
    return parser.parse_args()


def _selected_channels(train: np.ndarray, test: np.ndarray, max_channels: int | None, dataset: str) -> tuple[list[int], list[str]]:
    if max_channels is None or max_channels >= test.shape[1]:
        selected = list(range(test.shape[1]))
    else:
        train_sample = train[: min(len(train), 50000)]
        test_sample = test[: min(len(test), 100000)]
        channel_std = train_sample.std(axis=0) + test_sample.std(axis=0)
        selected = [int(idx) for idx in np.argsort(channel_std)[::-1] if channel_std[idx] > 1e-9][:max_channels]
    return selected, [f"{dataset.lower()}_tm_{idx:02d}" for idx in selected]


def _feature_matrix(values: np.ndarray) -> np.ndarray:
    delta = np.vstack([np.zeros((1, values.shape[1])), np.diff(values, axis=0)])
    abs_delta = np.abs(delta)
    return np.hstack([values, delta, abs_delta]).astype(np.float32)


def _events_from_score(
    score: np.ndarray,
    threshold_quantile: float,
    config: DetectorConfig,
    channels: list[str],
    values: np.ndarray,
) -> list[dict[str, int | float | str]]:
    threshold = float(np.quantile(score, threshold_quantile))
    events = _group_flags((score >= threshold).tolist(), config)
    for event in events:
        start = int(event["start"])
        end = int(event["end"])
        event["max_score"] = round(float(score[start : end + 1].max()), 4)
        deviation = np.abs(values[start : end + 1] - np.median(values, axis=0))
        channel_idx = int(np.argmax(deviation.max(axis=0)))
        event["primary_channel"] = channels[channel_idx]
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
    train = train[:, selected_indices]
    test = test[:, selected_indices]

    if args.train_samples and len(train) > args.train_samples:
        train = train[: args.train_samples]

    started = time.time()
    scaler = RobustScaler()
    train_features = scaler.fit_transform(_feature_matrix(train))
    test_features = scaler.transform(_feature_matrix(test))

    model = IsolationForest(
        n_estimators=args.estimators,
        max_samples=min(args.max_samples, len(train_features)),
        contamination=args.contamination,
        random_state=42,
        n_jobs=1,
    )
    model.fit(train_features)
    score = minmax(-model.score_samples(test_features))

    config = DetectorConfig(min_event_length=args.min_event_length, merge_gap=args.merge_gap)
    candidates = [args.threshold_quantile]
    if args.sweep:
        candidates = [0.95, 0.965, 0.975, 0.98, 0.985, 0.99, 0.9925, 0.995]

    results = []
    best = None
    for quantile in candidates:
        predictions = _events_from_score(score, quantile, config, channels, test)
        metrics = evaluate_binary_labels(labels.tolist(), predictions)
        result = {"threshold_quantile": quantile, "metrics": metrics, "predictions": predictions}
        results.append(result)
        if best is None or metrics["f1"] > best["metrics"]["f1"]:
            best = result

    assert best is not None
    output_dir = ARTIFACTS / "iforest" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction_csv(output_dir / "detected_anomalies.csv", best["predictions"])
    write_json(output_dir / "metrics.json", best["metrics"])
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "channels": channels,
                "limit_samples": args.limit_samples,
                "train_samples": len(train),
                "estimators": args.estimators,
                "max_samples": min(args.max_samples, len(train_features)),
                "contamination": args.contamination,
                "best_threshold_quantile": best["threshold_quantile"],
                "total_seconds": round(time.time() - started, 3),
                "sweep_results": [
                    {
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
