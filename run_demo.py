from pathlib import Path

from src.space_anomaly_sentinel.dashboard import write_dashboard
from src.space_anomaly_sentinel.detector import DetectorConfig, detect_anomalies
from src.space_anomaly_sentinel.evaluate import evaluate_predictions
from src.space_anomaly_sentinel.generate_demo_data import generate_demo_telemetry
from src.space_anomaly_sentinel.io_utils import read_telemetry, write_json, write_prediction_csv
from src.space_anomaly_sentinel.report import write_mission_report


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)

    telemetry_path = ARTIFACTS / "telemetry.csv"
    predictions_path = ARTIFACTS / "detected_anomalies.csv"
    metrics_path = ARTIFACTS / "metrics.json"
    report_path = ARTIFACTS / "mission_report.md"
    dashboard_path = ARTIFACTS / "dashboard.html"

    generate_demo_telemetry(telemetry_path, samples=1800, seed=42)
    rows = read_telemetry(telemetry_path)

    config = DetectorConfig(
        window=120,
        min_event_length=5,
        merge_gap=8,
        severity_threshold=18.0,
        channel_threshold=8.0,
    )
    predictions, scored_rows = detect_anomalies(rows, config)
    metrics = evaluate_predictions(rows, predictions)

    write_prediction_csv(predictions_path, predictions)
    write_json(metrics_path, metrics)
    write_mission_report(report_path, metrics, predictions)
    write_dashboard(dashboard_path, scored_rows, predictions, metrics)

    print("Space Anomaly Sentinel demo complete.")
    print(f"Telemetry: {telemetry_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Report: {report_path}")
    print(f"Dashboard: {dashboard_path}")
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
