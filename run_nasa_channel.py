import argparse
from pathlib import Path

from src.space_anomaly_sentinel.detector import DetectorConfig, detect_anomalies
from src.space_anomaly_sentinel.evaluate import evaluate_predictions
from src.space_anomaly_sentinel.io_utils import read_telemetry, write_json, write_prediction_csv
from src.space_anomaly_sentinel.nasa_dataset import convert_channel_to_csv, write_dataset_manifest


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Space Anomaly Sentinel on a NASA/JPL SMAP or MSL telemetry channel."
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Folder containing train/ and test/ .npy files.")
    parser.add_argument("--labels", type=Path, required=True, help="Path to labeled_anomalies.csv.")
    parser.add_argument("--channel", required=True, help="NASA/JPL anonymized channel id, for example P-1.")
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--severity-threshold", type=float, default=18.0)
    parser.add_argument("--channel-threshold", type=float, default=8.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    channel_dir = ARTIFACTS / "nasa_channels"
    telemetry_path = channel_dir / f"{args.channel}.csv"
    predictions_path = channel_dir / f"{args.channel}_detected_anomalies.csv"
    metrics_path = channel_dir / f"{args.channel}_metrics.json"
    manifest_path = channel_dir / "manifest.json"

    write_dataset_manifest(args.data_root, args.labels, manifest_path)
    convert_channel_to_csv(args.data_root, args.labels, args.channel, telemetry_path)
    rows = read_telemetry(telemetry_path)

    config = DetectorConfig(
        window=args.window,
        min_event_length=5,
        merge_gap=8,
        severity_threshold=args.severity_threshold,
        channel_threshold=args.channel_threshold,
    )
    predictions, _ = detect_anomalies(rows, config, channels=[args.channel])
    metrics = evaluate_predictions(rows, predictions)

    write_prediction_csv(predictions_path, predictions)
    write_json(metrics_path, metrics)

    print(f"NASA/JPL channel: {args.channel}")
    print(f"Telemetry CSV: {telemetry_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Manifest: {manifest_path}")
    print(
        "F1={f1:.3f}, precision={precision:.3f}, recall={recall:.3f}".format(
            f1=metrics["f1"], precision=metrics["precision"], recall=metrics["recall"]
        )
    )


if __name__ == "__main__":
    main()
