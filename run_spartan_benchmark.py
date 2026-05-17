import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.space_anomaly_sentinel.benchmark_dataset import find_benchmark_files
from src.space_anomaly_sentinel.detector import DetectorConfig, _group_flags
from src.space_anomaly_sentinel.evaluate import evaluate_binary_labels
from src.space_anomaly_sentinel.io_utils import write_json, write_prediction_csv
from src.space_anomaly_sentinel.spartan_external import score_spartan_channels


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SPARTAN_REPO = ROOT / "external" / "SPARTAN"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run external SPARTAN symbolic anomaly baseline.")
    parser.add_argument("--dataset", choices=["SMAP", "MSL"], default="MSL")
    parser.add_argument("--data-dir", type=Path, default=DATA / "benchmark")
    parser.add_argument("--max-channels", type=int, default=6)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--word-length", type=int, default=8)
    parser.add_argument("--alphabet-size", type=int, default=4)
    parser.add_argument("--neighbors", type=int, default=50)
    parser.add_argument("--threshold-quantile", type=float, default=0.985)
    parser.add_argument("--merge-gap", type=int, default=50)
    parser.add_argument("--min-event-length", type=int, default=10)
    parser.add_argument("--limit-samples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = args.dataset.upper()
    files = find_benchmark_files(args.data_dir / dataset, dataset)
    test = np.load(files["test"])
    labels = np.load(files["label"]).astype(int).reshape(-1)
    if args.limit_samples is not None:
        test = test[: args.limit_samples]
        labels = labels[: args.limit_samples]
    channel_std = test.std(axis=0)
    candidate_indices = [int(idx) for idx in np.argsort(channel_std)[::-1] if channel_std[idx] > 1e-9]
    selected_indices = candidate_indices[: args.max_channels]
    channel_count = len(selected_indices)
    channels = [f"{dataset.lower()}_tm_{idx:02d}" for idx in selected_indices]

    started = time.time()
    combined, scores_by_channel, timings = score_spartan_channels(
        test,
        selected_indices,
        channels,
        SPARTAN_REPO,
        window_size=args.window_size,
        word_length=args.word_length,
        alphabet_size=args.alphabet_size,
        neighbors=args.neighbors,
    )
    threshold = float(np.quantile(combined, args.threshold_quantile))
    flags = combined >= threshold
    config = DetectorConfig(min_event_length=args.min_event_length, merge_gap=args.merge_gap)
    predictions = _group_flags(flags.tolist(), config)

    for event in predictions:
        start = int(event["start"])
        end = int(event["end"])
        event["max_score"] = round(float(combined[start : end + 1].max()), 4)
        channel_scores = [float(scores[start : end + 1].max()) for scores in scores_by_channel]
        event["primary_channel"] = channels[int(np.argmax(channel_scores))]

    metrics = evaluate_binary_labels(labels.tolist(), predictions)
    output_dir = ARTIFACTS / "spartan" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction_csv(output_dir / "detected_anomalies.csv", predictions)
    write_json(output_dir / "metrics.json", metrics)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "channels": channels,
                "window_size": args.window_size,
                "word_length": args.word_length,
                "alphabet_size": args.alphabet_size,
                "neighbors": args.neighbors,
                "threshold_quantile": args.threshold_quantile,
                "threshold": threshold,
                "limit_samples": args.limit_samples,
                "timings_seconds": timings,
                "total_seconds": round(time.time() - started, 3),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Dataset: {dataset}")
    print(f"Channels: {channel_count}")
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
