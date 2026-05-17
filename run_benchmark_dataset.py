import argparse
from pathlib import Path

from src.space_anomaly_sentinel.benchmark_dataset import (
    convert_multivariate_to_csv,
    download_benchmark_zip,
    extract_benchmark_zip,
    find_benchmark_files,
    write_benchmark_manifest,
)
from src.space_anomaly_sentinel.detector import DetectorConfig, detect_anomalies
from src.space_anomaly_sentinel.evaluate import evaluate_binary_labels, evaluate_predictions
from src.space_anomaly_sentinel.fast_detector import detect_numpy_baseline
from src.space_anomaly_sentinel.io_utils import read_telemetry, write_json, write_prediction_csv
from src.space_anomaly_sentinel.report import write_mission_report


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run on benchmark SMAP/MSL multivariate telemetry data.")
    parser.add_argument("--dataset", choices=["SMAP", "MSL"], default="SMAP")
    parser.add_argument("--download", action="store_true", help="Download the benchmark zip before running.")
    parser.add_argument("--data-dir", type=Path, default=DATA / "benchmark")
    parser.add_argument("--max-channels", type=int, default=None)
    parser.add_argument("--window", type=int, default=160)
    parser.add_argument("--severity-threshold", type=float, default=28.0)
    parser.add_argument("--channel-threshold", type=float, default=9.0)
    parser.add_argument("--csv-detector", action="store_true", help="Use the slower interpretable CSV detector.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = args.dataset.upper()
    dataset_root = args.data_dir / dataset
    output_dir = ARTIFACTS / "benchmark" / dataset

    if args.download:
        zip_path = download_benchmark_zip(dataset, args.data_dir)
        extract_benchmark_zip(zip_path, dataset_root)

    files = find_benchmark_files(dataset_root, dataset)
    write_benchmark_manifest(dataset, files, output_dir / "manifest.json")
    config = DetectorConfig(
        window=args.window,
        min_event_length=5,
        merge_gap=12,
        severity_threshold=args.severity_threshold,
        channel_threshold=args.channel_threshold,
    )
    telemetry_path = output_dir / f"{dataset.lower()}_telemetry.csv"
    if args.csv_detector:
        telemetry_path, channels = convert_multivariate_to_csv(
            dataset,
            files,
            telemetry_path,
            max_channels=args.max_channels,
        )
        rows = read_telemetry(telemetry_path)
        predictions, _ = detect_anomalies(rows, config, channels=channels)
        metrics = evaluate_predictions(rows, predictions)
    else:
        import numpy as np

        train = np.load(files["train"])
        test = np.load(files["test"])
        labels = np.load(files["label"]).astype(int).reshape(-1)
        channel_count = test.shape[1] if args.max_channels is None else min(args.max_channels, test.shape[1])
        channels = [f"{dataset.lower()}_tm_{idx:02d}" for idx in range(channel_count)]
        predictions, _ = detect_numpy_baseline(train[:, :channel_count], test[:, :channel_count], channels, config)
        metrics = evaluate_binary_labels(labels.tolist(), predictions)

    write_prediction_csv(output_dir / "detected_anomalies.csv", predictions)
    write_json(output_dir / "metrics.json", metrics)
    write_mission_report(output_dir / "mission_report.md", metrics, predictions)

    print(f"Dataset: {dataset}")
    if args.csv_detector:
        print(f"Telemetry CSV: {telemetry_path}")
    print(f"Predictions: {output_dir / 'detected_anomalies.csv'}")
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
