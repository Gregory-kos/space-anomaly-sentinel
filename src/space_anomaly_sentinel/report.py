from pathlib import Path


def write_mission_report(
    path: Path,
    metrics: dict[str, float | int | None],
    predictions: list[dict[str, int | float | str]],
) -> None:
    lines = [
        "# Mission Operations Anomaly Report",
        "",
        "## Executive summary",
        "",
        "Space Anomaly Sentinel analyzed simulated spacecraft telemetry and grouped abnormal samples into mission events.",
        "The detector is designed for interpretable early warning in ground operations, rover monitoring, and long-duration mission support.",
        "",
        "## Detection metrics",
        "",
        f"- Truth events: {metrics['truth_events']}",
        f"- Predicted events: {metrics['predicted_events']}",
        f"- Precision: {metrics['precision']}",
        f"- Recall: {metrics['recall']}",
        f"- F1 score: {metrics['f1']}",
        f"- Median detection latency: {metrics['median_detection_latency_samples']} samples",
        "",
        "## Predicted anomaly events",
        "",
        "| Start | End | Duration | Primary channel | Max score |",
        "| ---: | ---: | ---: | --- | ---: |",
    ]

    for event in predictions:
        lines.append(
            f"| {event['start']} | {event['end']} | {event['duration']} | "
            f"{event['primary_channel']} | {event['max_score']} |"
        )

    lines.extend(
        [
            "",
            "## Operational interpretation",
            "",
            "A useful spacecraft anomaly system should do more than flag outliers. It should show when the event started,",
            "which subsystem contributed most, how persistent the deviation was, and whether it overlaps with known command modes.",
            "This report keeps those elements explicit so an operator can triage alerts quickly.",
        ]
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
