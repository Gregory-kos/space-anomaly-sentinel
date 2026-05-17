import argparse
import csv
import json
import subprocess
import sys
import time
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from src.space_anomaly_sentinel.benchmark_dataset import find_benchmark_files


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
DEFAULT_CONFIGS = {
    "MSL": ROOT / "configs" / "system_msl_best.json",
    "SMAP": ROOT / "configs" / "system_smap_quick.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the mission-control anomaly intelligence demo.")
    parser.add_argument("--dataset", choices=["MSL", "SMAP"], default="MSL")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "benchmark")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--replay-speed", type=float, default=50.0)
    parser.add_argument("--dashboard-points", type=int, default=1400)
    parser.add_argument("--skip-system-run", action="store_true")
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_predictions(path: Path) -> list[dict[str, int | float | str]]:
    rows = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "start": int(float(row["start"])),
                    "end": int(float(row["end"])),
                    "duration": int(float(row["duration"])),
                    "max_score": float(row["max_score"]) if row.get("max_score") else 0.0,
                    "primary_channel": row.get("primary_channel", "unknown"),
                }
            )
    return rows


def _run_system(config_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "run_system.py",
        "--config",
        str(config_path),
        "--output-dir",
        str(output_dir),
    ]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    (output_dir / "system_stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (output_dir / "system_stderr.txt").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise SystemExit(
            "System run failed. See "
            f"{output_dir / 'system_stderr.txt'}\n\n{completed.stderr[-2000:]}"
        )


def _load_benchmark_arrays(data_dir: Path, dataset: str, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    files = find_benchmark_files(data_dir / dataset, dataset)
    train = np.load(files["train"])
    test = np.load(files["test"])
    labels = np.load(files["label"]).astype(int).reshape(-1)
    limit_samples = config.get("limit_samples")
    if limit_samples is not None and int(limit_samples) > 0:
        test = test[: int(limit_samples)]
        labels = labels[: int(limit_samples)]
    return train, test, labels


def _channel_indices(channels: list[str]) -> list[int]:
    indices = []
    for channel in channels:
        try:
            indices.append(int(channel.rsplit("_", 1)[1]))
        except (IndexError, ValueError):
            indices.append(len(indices))
    return indices


def _truth_intervals(labels: np.ndarray) -> list[tuple[int, int]]:
    intervals = []
    start = None
    for idx, label in enumerate(labels):
        if int(label) == 1 and start is None:
            start = idx
        elif int(label) == 0 and start is not None:
            intervals.append((start, idx - 1))
            start = None
    if start is not None:
        intervals.append((start, len(labels) - 1))
    return intervals


def _robust_z(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    median = np.median(train, axis=0)
    mad = np.median(np.abs(train - median), axis=0)
    scale = 1.4826 * np.where(mad < 1e-9, 1.0, mad)
    return (test - median) / scale


def _classify_alert(row: dict[str, Any], channel_count: int) -> list[str]:
    duration = int(row["event"]["duration"])
    triage = row["triage"]
    context = row["temporal_context"]
    detectors = set(triage["supporting_detectors"])
    channel_evidence = row["channel_evidence"]
    tags = []
    if duration <= 100:
        tags.append("sharp transient")
    if duration >= 1000:
        tags.append("sustained contextual shift")
    if {"spartan", "mp", "kshape"} & detectors:
        tags.append("shape or sequence novelty")
    if triage["supporting_detector_count"] >= 3:
        tags.append("cross-detector consensus")
    if len(channel_evidence) >= max(2, min(4, channel_count // 2)):
        tags.append("multichannel subsystem behavior")
    if abs(float(context["pre_event_shift"])) > 0.1 or abs(float(context["post_event_shift"])) > 0.1:
        tags.append("regime transition")
    return tags or ["low-confidence anomaly candidate"]


def _root_cause_rows(
    evidence: list[dict[str, Any]],
    train_selected: np.ndarray,
    test_selected: np.ndarray,
    channels: list[str],
) -> list[dict[str, Any]]:
    z = np.abs(_robust_z(train_selected, test_selected))
    rows = []
    for alert in evidence:
        event = alert["event"]
        start = int(event["start"])
        end = int(event["end"])
        span = z[start : end + 1]
        detector_channel_evidence = alert.get("channel_evidence", {})
        channel_rows = []
        for idx, channel in enumerate(channels):
            values = span[:, idx]
            peak = float(values.max()) if len(values) else 0.0
            threshold = max(3.0, float(np.quantile(z[:, idx], 0.98)))
            crossings = np.flatnonzero(values >= threshold)
            first = int(crossings[0] + start) if len(crossings) else None
            detector_info = detector_channel_evidence.get(channel, {})
            channel_rows.append(
                {
                    "channel": channel,
                    "peak_z": round(peak, 2),
                    "first_crossing": first,
                    "threshold": round(threshold, 2),
                    "detector_max": float(detector_info.get("max_score", 0.0)),
                    "detector_mean": float(detector_info.get("mean_score", 0.0)),
                }
            )
        has_detector_evidence = any(row["detector_max"] > 0 for row in channel_rows)
        channel_rows = sorted(
            channel_rows,
            key=lambda item: (
                -item["detector_max"] if has_detector_evidence else 0.0,
                item["first_crossing"] is None,
                item["first_crossing"] if item["first_crossing"] is not None else 10**12,
                -item["peak_z"],
            ),
        )
        leading = channel_rows[0]
        propagated = [row for row in channel_rows[1:] if row["first_crossing"] is not None][:3]
        tags = _classify_alert(alert, len(channels))
        if propagated and leading["first_crossing"] is not None:
            delays = [
                f"{row['channel']} +{int(row['first_crossing']) - int(leading['first_crossing'])} samples"
                for row in propagated
            ]
        else:
            delays = []
        rows.append(
            {
                "alert_id": alert["alert_id"],
                "leading_channel": leading["channel"],
                "leading_peak_z": leading["peak_z"],
                "first_crossing": leading["first_crossing"],
                "evidence_basis": "robust threshold crossing" if leading["first_crossing"] is not None else "detector channel evidence",
                "propagation": delays,
                "tags": tags,
                "hypothesis": _hypothesis_text(alert, leading["channel"], tags, delays),
                "channel_rows": channel_rows[:5],
            }
        )
    return rows


def _hypothesis_text(alert: dict[str, Any], leading_channel: str, tags: list[str], delays: list[str]) -> str:
    event = alert["event"]
    severity = alert["triage"]["severity"]
    detector_text = ", ".join(alert["triage"]["supporting_detectors"]) or "detector evidence"
    tag_text = ", ".join(tags)
    propagation_text = f" Early propagation: {'; '.join(delays)}." if delays else ""
    lead_channel_info = alert.get("channel_evidence", {}).get(leading_channel, {})
    if lead_channel_info:
        lead_text = (
            f"The strongest channel-level detector evidence points to {leading_channel} "
            f"(max score {lead_channel_info.get('max_score')})."
        )
    else:
        lead_text = f"The leading channel estimate is {leading_channel}."
    return (
        f"{severity.upper()} event from sample {event['start']} to {event['end']} is best treated as "
        f"{tag_text}. {lead_text} The {detector_text} streams support the promotion to a mission alert."
        f"{propagation_text}"
    )


def _sample_indices(n_samples: int, max_points: int) -> np.ndarray:
    if n_samples <= max_points:
        return np.arange(n_samples, dtype=int)
    return np.unique(np.linspace(0, n_samples - 1, max_points).astype(int))


def _scale(value: float, low: float, high: float, height: int) -> float:
    if abs(high - low) < 1e-9:
        return height / 2
    y = height - ((value - low) / (high - low)) * height
    return float(np.clip(y, 0.0, float(height)))


def _format_crossing(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def _polyline(values: np.ndarray, indices: np.ndarray, width: int, height: int) -> str:
    sampled = values[indices]
    low = float(np.percentile(sampled, 1))
    high = float(np.percentile(sampled, 99))
    if high <= low:
        low = float(sampled.min())
        high = float(sampled.max())
    points = []
    for idx, value in zip(indices, sampled):
        x = idx / max(1, len(values) - 1) * width
        y = _scale(float(value), low, high, height)
        points.append(f"{x:.2f},{y:.2f}")
    return " ".join(points)


def _rects(intervals: list[tuple[int, int]], n_samples: int, width: int, height: int, class_name: str) -> str:
    rects = []
    for start, end in intervals:
        x = start / max(1, n_samples) * width
        w = max(1.5, (end - start + 1) / max(1, n_samples) * width)
        rects.append(f'<rect class="{class_name}" x="{x:.2f}" y="0" width="{w:.2f}" height="{height}" />')
    return "\n".join(rects)


def _write_dashboard(
    path: Path,
    dataset: str,
    metrics: dict[str, Any],
    test_selected: np.ndarray,
    labels: np.ndarray,
    channels: list[str],
    predictions: list[dict[str, int | float | str]],
    evidence: list[dict[str, Any]],
    root_causes: list[dict[str, Any]],
    dashboard_points: int,
) -> None:
    width = 1100
    height = 120
    n_samples = len(labels)
    sample_idx = _sample_indices(n_samples, dashboard_points)
    truth = _truth_intervals(labels)
    predicted_intervals = [(int(row["start"]), int(row["end"])) for row in predictions]
    alert_by_id = {row["alert_id"]: row for row in root_causes}

    channel_sections = []
    for idx, channel in enumerate(channels):
        channel_sections.append(
            f"""
            <section class="channel-panel">
              <div class="channel-title">
                <span>{escape(channel)}</span>
                <small>selected telemetry stream</small>
              </div>
              <svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(channel)} replay chart">
                {_rects(truth, n_samples, width, height, "truth")}
                {_rects(predicted_intervals, n_samples, width, height, "alert")}
                <polyline points="{_polyline(test_selected[:, idx], sample_idx, width, height)}" />
              </svg>
            </section>
            """
        )

    alert_rows = []
    for row in evidence:
        event = row["event"]
        triage = row["triage"]
        root = alert_by_id.get(row["alert_id"], {})
        tags = ", ".join(root.get("tags", []))
        alert_rows.append(
            "<tr>"
            f"<td>{escape(row['alert_id'])}</td>"
            f"<td>{event['start']}-{event['end']}</td>"
            f"<td>{event['duration']}</td>"
            f"<td><span class='severity {triage['severity']}'>{triage['severity']}</span></td>"
            f"<td>{triage['confidence']}</td>"
            f"<td>{escape(str(root.get('leading_channel', event['primary_channel'])))}</td>"
            f"<td>{escape(tags)}</td>"
            "</tr>"
        )

    root_cards = []
    for row in root_causes:
        channel_lines = "".join(
            f"<li><strong>{escape(item['channel'])}</strong>: detector max {item['detector_max']:.4f}, "
            f"peak z {item['peak_z']}, first crossing {_format_crossing(item['first_crossing'])}</li>"
            for item in row["channel_rows"]
        )
        root_cards.append(
            f"""
            <article class="root-card">
              <h3>{escape(row['alert_id'])}</h3>
              <p>{escape(row['hypothesis'])}</p>
              <ul>{channel_lines}</ul>
            </article>
            """
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Mission Control Copilot - {escape(dataset)}</title>
  <style>
    :root {{
      --ink: #1d2733;
      --muted: #647181;
      --line: #d9e0e8;
      --panel: #ffffff;
      --page: #f3f5f8;
      --accent: #0f766e;
      --amber: #b7791f;
      --red: #b42318;
      --blue: #2563eb;
    }}
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      color: var(--ink);
      background: var(--page);
    }}
    header {{
      background: #15191f;
      color: white;
      padding: 22px 28px;
      border-bottom: 4px solid var(--accent);
    }}
    header h1 {{
      margin: 0 0 4px;
      font-size: 26px;
      letter-spacing: 0;
    }}
    header p {{
      margin: 0;
      color: #c7d1dc;
    }}
    main {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .metric, .channel-panel, .table-panel, .root-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    .metric {{
      padding: 12px 14px;
    }}
    .metric span {{
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
    }}
    .metric strong {{
      display: block;
      margin-top: 5px;
      font-size: 24px;
    }}
    .channel-panel, .table-panel {{
      padding: 14px;
      margin-bottom: 12px;
    }}
    .channel-title {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 8px;
    }}
    .channel-title span {{
      font-weight: 700;
    }}
    .channel-title small {{
      color: var(--muted);
    }}
    svg {{
      width: 100%;
      height: auto;
      background: #fbfcfe;
      border: 1px solid #e7ecf2;
    }}
    polyline {{
      fill: none;
      stroke: var(--blue);
      stroke-width: 2;
    }}
    .truth {{
      fill: rgba(15, 118, 110, 0.14);
    }}
    .alert {{
      fill: rgba(180, 35, 24, 0.18);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid #e4e9ef;
      padding: 9px 8px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-weight: 700;
    }}
    .severity {{
      display: inline-block;
      min-width: 68px;
      padding: 3px 7px;
      border-radius: 6px;
      color: white;
      text-align: center;
      font-size: 12px;
    }}
    .critical {{ background: var(--red); }}
    .warning {{ background: var(--amber); }}
    .watch {{ background: #6b7280; }}
    .advisory {{ background: var(--accent); }}
    .root-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 12px;
    }}
    .root-card {{
      padding: 14px;
    }}
    .root-card h3 {{
      margin: 0 0 8px;
      font-size: 16px;
    }}
    .root-card p {{
      margin: 0 0 10px;
      line-height: 1.45;
    }}
    .root-card ul {{
      margin: 0;
      padding-left: 18px;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <header>
    <h1>Mission Control Copilot - {escape(dataset)}</h1>
    <p>Live-replay view of real NASA/JPL telemetry with promoted alerts, truth windows, and root-cause hypotheses.</p>
  </header>
  <main>
    <section class="metrics">
      <div class="metric"><span>Precision</span><strong>{metrics['precision']}</strong></div>
      <div class="metric"><span>Recall</span><strong>{metrics['recall']}</strong></div>
      <div class="metric"><span>F1</span><strong>{metrics['f1']}</strong></div>
      <div class="metric"><span>Truth Events</span><strong>{metrics['truth_events']}</strong></div>
      <div class="metric"><span>Mission Alerts</span><strong>{metrics['predicted_events']}</strong></div>
      <div class="metric"><span>Median Latency</span><strong>{metrics['median_detection_latency_samples']}</strong></div>
    </section>
    <section class="table-panel">
      <h2>Promoted Mission Alerts</h2>
      <table>
        <thead><tr><th>ID</th><th>Range</th><th>Duration</th><th>Severity</th><th>Confidence</th><th>Likely Lead</th><th>Pattern</th></tr></thead>
        <tbody>{''.join(alert_rows)}</tbody>
      </table>
    </section>
    {''.join(channel_sections)}
    <section class="root-grid">
      {''.join(root_cards)}
    </section>
  </main>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _chart_points(values: np.ndarray, indices: np.ndarray, width: int, height: int) -> list[list[float]]:
    sampled = values[indices]
    low = float(np.percentile(sampled, 1))
    high = float(np.percentile(sampled, 99))
    if high <= low:
        low = float(sampled.min())
        high = float(sampled.max())
    return [
        [
            round(float(idx / max(1, len(values) - 1) * width), 2),
            round(_scale(float(value), low, high, height), 2),
        ]
        for idx, value in zip(indices, sampled)
    ]


def _interval_payload(intervals: list[tuple[int, int]]) -> list[dict[str, int]]:
    return [{"start": int(start), "end": int(end)} for start, end in intervals]


def _interactive_alerts(evidence: list[dict[str, Any]], root_causes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    root_by_id = {row["alert_id"]: row for row in root_causes}
    alerts = []
    for row in evidence:
        event = row["event"]
        triage = row["triage"]
        root = root_by_id.get(row["alert_id"], {})
        detector_rows = [
            {
                "name": name,
                "max": info["max"],
                "mean": info["mean"],
                "support": info["support"],
                "active": info["active"],
            }
            for name, info in row["detector_evidence"].items()
            if info.get("active", False)
        ]
        channel_rows = [
            {
                "channel": channel,
                "max": info["max_score"],
                "mean": info["mean_score"],
                "support": info["support"],
            }
            for channel, info in row["channel_evidence"].items()
        ]
        alerts.append(
            {
                "id": row["alert_id"],
                "start": int(event["start"]),
                "end": int(event["end"]),
                "duration": int(event["duration"]),
                "severity": triage["severity"],
                "confidence": float(triage["confidence"]),
                "primary_channel": event["primary_channel"],
                "leading_channel": root.get("leading_channel", event["primary_channel"]),
                "tags": root.get("tags", []),
                "hypothesis": root.get("hypothesis", ""),
                "detectors": detector_rows,
                "channels": channel_rows,
            }
        )
    return alerts


def _write_interactive_app(
    path: Path,
    dataset: str,
    metrics: dict[str, Any],
    test_selected: np.ndarray,
    labels: np.ndarray,
    channels: list[str],
    evidence: list[dict[str, Any]],
    root_causes: list[dict[str, Any]],
    arena_rows: list[dict[str, Any]],
    replay_speed: float,
    dashboard_points: int,
) -> None:
    width = 1000
    height = 120
    n_samples = len(labels)
    sample_idx = _sample_indices(n_samples, dashboard_points)
    payload = {
        "dataset": dataset,
        "sample_count": int(n_samples),
        "replay_speed": float(replay_speed),
        "metrics": metrics,
        "truth_intervals": _interval_payload(_truth_intervals(labels)),
        "alerts": _interactive_alerts(evidence, root_causes),
        "channels": [
            {
                "name": channel,
                "points": _chart_points(test_selected[:, idx], sample_idx, width, height),
            }
            for idx, channel in enumerate(channels)
        ],
        "arena": arena_rows[:10],
    }
    data_json = json.dumps(payload, separators=(",", ":"))
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Mission Control Interactive App</title>
  <style>
    :root {
      --bg: #eef2f6;
      --panel: #ffffff;
      --ink: #17202a;
      --muted: #647181;
      --line: #d8e0ea;
      --accent: #0f766e;
      --blue: #2563eb;
      --red: #b42318;
      --amber: #b7791f;
      --slate: #475569;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
    }
    header {
      display: grid;
      grid-template-columns: minmax(240px, 1fr) auto;
      gap: 16px;
      align-items: center;
      background: #15191f;
      color: #fff;
      padding: 16px 22px;
      border-bottom: 4px solid var(--accent);
    }
    h1 {
      margin: 0;
      font-size: 24px;
      letter-spacing: 0;
    }
    header p {
      margin: 4px 0 0;
      color: #c8d1dc;
      font-size: 13px;
    }
    button, select, input[type="range"] {
      font: inherit;
    }
    button {
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      border-radius: 7px;
      padding: 8px 10px;
      cursor: pointer;
    }
    button:hover { border-color: #9fb0c1; }
    .top-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }
    main {
      max-width: 1440px;
      margin: 0 auto;
      padding: 16px;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(6, minmax(120px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .metric, .panel, .chart-card, .inspector {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }
    .metric {
      padding: 10px 12px;
    }
    .metric span {
      display: block;
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
    }
    .metric strong {
      display: block;
      margin-top: 4px;
      font-size: 22px;
    }
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 380px;
      gap: 12px;
    }
    .panel {
      padding: 12px;
      margin-bottom: 12px;
    }
    .panel h2 {
      margin: 0 0 10px;
      font-size: 16px;
    }
    .control-strip {
      display: grid;
      grid-template-columns: auto 1fr auto;
      gap: 10px;
      align-items: center;
    }
    .sample-readout {
      min-width: 170px;
      text-align: right;
      color: var(--muted);
      font-size: 13px;
    }
    input[type="range"] {
      width: 100%;
    }
    .timeline {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 10px;
    }
    .alert-pill {
      display: inline-flex;
      gap: 6px;
      align-items: center;
      border-radius: 999px;
      padding: 6px 9px;
      border: 1px solid var(--line);
      background: #fff;
      font-size: 12px;
    }
    .alert-pill.active {
      border-color: var(--blue);
      box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.12);
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--slate);
    }
    .dot.critical { background: var(--red); }
    .dot.warning { background: var(--amber); }
    .dot.watch { background: var(--slate); }
    .chart-card {
      padding: 10px;
      margin-bottom: 10px;
    }
    .chart-head {
      display: flex;
      justify-content: space-between;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
    }
    .chart-head strong {
      color: var(--ink);
      font-size: 13px;
    }
    svg {
      width: 100%;
      height: auto;
      background: #fbfcfe;
      border: 1px solid #e5ebf2;
    }
    polyline {
      fill: none;
      stroke: var(--blue);
      stroke-width: 2;
    }
    .truth-band { fill: rgba(15, 118, 110, 0.14); }
    .alert-band { fill: rgba(180, 35, 24, 0.18); }
    .cursor-line {
      stroke: #111827;
      stroke-width: 1.5;
      stroke-dasharray: 4 4;
    }
    .inspector {
      padding: 12px;
      position: sticky;
      top: 12px;
      align-self: start;
    }
    .inspector h2 {
      margin: 0 0 4px;
      font-size: 18px;
    }
    .badge-row {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      margin: 8px 0;
    }
    .badge {
      border-radius: 999px;
      padding: 4px 8px;
      background: #eef2f6;
      font-size: 12px;
      color: var(--slate);
    }
    .severity {
      display: inline-block;
      border-radius: 6px;
      color: #fff;
      padding: 3px 7px;
      font-size: 12px;
    }
    .severity.critical { background: var(--red); }
    .severity.warning { background: var(--amber); }
    .severity.watch { background: var(--slate); }
    .severity.advisory { background: var(--accent); }
    .hypothesis {
      line-height: 1.45;
      font-size: 13px;
      color: #273444;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }
    th, td {
      border-bottom: 1px solid #e6ebf2;
      padding: 7px 6px;
      text-align: left;
      vertical-align: top;
    }
    th {
      color: var(--muted);
      font-weight: 700;
    }
    .arena-table {
      margin-top: 8px;
    }
    @media (max-width: 980px) {
      header, .workspace, .control-strip {
        grid-template-columns: 1fr;
      }
      .top-actions {
        justify-content: flex-start;
      }
      .metrics {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      .inspector {
        position: static;
      }
    }
  </style>
</head>
<body>
  <script id="mission-data" type="application/json">__DATA__</script>
  <header>
    <div>
      <h1>Mission Control Copilot</h1>
      <p id="subtitle"></p>
    </div>
    <div class="top-actions">
      <button id="playBtn" type="button">Play</button>
      <button id="prevAlertBtn" type="button">Prev Alert</button>
      <button id="nextAlertBtn" type="button">Next Alert</button>
      <select id="speedSelect" aria-label="Replay speed">
        <option value="10">10 samples/tick</option>
        <option value="50" selected>50 samples/tick</option>
        <option value="250">250 samples/tick</option>
        <option value="1000">1000 samples/tick</option>
      </select>
    </div>
  </header>
  <main>
    <section class="metrics" id="metrics"></section>
    <section class="workspace">
      <div>
        <section class="panel">
          <div class="control-strip">
            <button id="resetBtn" type="button">Reset</button>
            <input id="sampleSlider" type="range" min="0" value="0">
            <div class="sample-readout" id="sampleReadout"></div>
          </div>
          <div class="timeline" id="timeline"></div>
        </section>
        <section id="charts"></section>
        <section class="panel">
          <h2>Benchmark Arena</h2>
          <table class="arena-table" id="arenaTable"></table>
        </section>
      </div>
      <aside class="inspector" id="inspector"></aside>
    </section>
  </main>
  <script>
    const data = JSON.parse(document.getElementById("mission-data").textContent);
    const state = {
      sample: 0,
      playing: false,
      selectedIndex: data.alerts.length ? 0 : -1,
      timer: null
    };
    const width = 1000;
    const height = 120;
    const subtitle = document.getElementById("subtitle");
    const metricsEl = document.getElementById("metrics");
    const slider = document.getElementById("sampleSlider");
    const readout = document.getElementById("sampleReadout");
    const chartsEl = document.getElementById("charts");
    const timelineEl = document.getElementById("timeline");
    const inspectorEl = document.getElementById("inspector");
    const playBtn = document.getElementById("playBtn");
    const speedSelect = document.getElementById("speedSelect");

    subtitle.textContent = `${data.dataset} telemetry replay | ${data.sample_count.toLocaleString()} samples | ${data.alerts.length} promoted mission alerts`;
    slider.max = Math.max(0, data.sample_count - 1);
    speedSelect.value = String(data.replay_speed || 50);

    function xForSample(sample) {
      return sample / Math.max(1, data.sample_count - 1) * width;
    }
    function pctWidth(start, end) {
      return Math.max(1.5, (end - start + 1) / Math.max(1, data.sample_count) * width);
    }
    function bandRects(rows, className) {
      return rows.map(row => {
        const x = xForSample(row.start);
        const w = pctWidth(row.start, row.end);
        return `<rect class="${className}" x="${x.toFixed(2)}" y="0" width="${w.toFixed(2)}" height="${height}"></rect>`;
      }).join("");
    }
    function renderMetrics() {
      const metricRows = [
        ["Precision", data.metrics.precision],
        ["Recall", data.metrics.recall],
        ["F1", data.metrics.f1],
        ["Truth Events", data.metrics.truth_events],
        ["Alerts", data.metrics.predicted_events],
        ["Median Latency", data.metrics.median_detection_latency_samples]
      ];
      metricsEl.innerHTML = metricRows.map(([label, value]) => (
        `<div class="metric"><span>${label}</span><strong>${value}</strong></div>`
      )).join("");
    }
    function renderTimeline() {
      timelineEl.innerHTML = data.alerts.map((alert, idx) => (
        `<button class="alert-pill ${idx === state.selectedIndex ? "active" : ""}" data-alert-index="${idx}" type="button">
          <span class="dot ${alert.severity}"></span>${alert.id} ${alert.start}-${alert.end}
        </button>`
      )).join("");
      timelineEl.querySelectorAll("[data-alert-index]").forEach(button => {
        button.addEventListener("click", () => selectAlert(Number(button.dataset.alertIndex), true));
      });
    }
    function renderCharts() {
      const alertBands = data.alerts.map(alert => ({ start: alert.start, end: alert.end }));
      chartsEl.innerHTML = data.channels.map(channel => {
        const points = channel.points.map(([x, y]) => `${x},${y}`).join(" ");
        return `<article class="chart-card">
          <div class="chart-head"><strong>${channel.name}</strong><span>truth bands: green | promoted alerts: red</span></div>
          <svg viewBox="0 0 ${width} ${height}" data-chart="${channel.name}">
            ${bandRects(data.truth_intervals, "truth-band")}
            ${bandRects(alertBands, "alert-band")}
            <polyline points="${points}"></polyline>
            <line class="cursor-line" x1="0" y1="0" x2="0" y2="${height}"></line>
          </svg>
        </article>`;
      }).join("");
    }
    function detectorTable(alert) {
      const rows = alert.detectors.map(detector => (
        `<tr><td>${detector.name}</td><td>${detector.max}</td><td>${detector.mean}</td><td>${detector.support ? "yes" : "no"}</td></tr>`
      )).join("");
      return `<table><thead><tr><th>Detector</th><th>Max</th><th>Mean</th><th>Support</th></tr></thead><tbody>${rows}</tbody></table>`;
    }
    function channelTable(alert) {
      const rows = alert.channels.map(channel => (
        `<tr><td>${channel.channel}</td><td>${channel.max}</td><td>${channel.mean}</td><td>${channel.support ? "yes" : "no"}</td></tr>`
      )).join("");
      return `<table><thead><tr><th>Channel</th><th>Max</th><th>Mean</th><th>Support</th></tr></thead><tbody>${rows}</tbody></table>`;
    }
    function renderInspector() {
      if (state.selectedIndex < 0 || !data.alerts.length) {
        inspectorEl.innerHTML = "<h2>No promoted alerts</h2>";
        return;
      }
      const alert = data.alerts[state.selectedIndex];
      const tags = alert.tags.map(tag => `<span class="badge">${tag}</span>`).join("");
      inspectorEl.innerHTML = `<h2>${alert.id}</h2>
        <div><span class="severity ${alert.severity}">${alert.severity}</span></div>
        <div class="badge-row">
          <span class="badge">range ${alert.start}-${alert.end}</span>
          <span class="badge">${alert.duration} samples</span>
          <span class="badge">confidence ${alert.confidence}</span>
          <span class="badge">lead ${alert.leading_channel}</span>
        </div>
        <p class="hypothesis">${alert.hypothesis}</p>
        <div class="badge-row">${tags}</div>
        <h3>Detector Evidence</h3>
        ${detectorTable(alert)}
        <h3>Channel Evidence</h3>
        ${channelTable(alert)}`;
    }
    function renderArena() {
      const header = "<thead><tr><th>Rank</th><th>Run</th><th>Mean F1</th><th>Best F1</th><th>Alerts</th></tr></thead>";
      const rows = data.arena.map((row, idx) => (
        `<tr><td>${idx + 1}</td><td>${row.name}</td><td>${Number(row.mean_f1).toFixed(4)}</td><td>${Number(row.best_f1).toFixed(4)}</td><td>${row.alerts}</td></tr>`
      )).join("");
      document.getElementById("arenaTable").innerHTML = `${header}<tbody>${rows}</tbody>`;
    }
    function updateSample(sample) {
      state.sample = Math.max(0, Math.min(data.sample_count - 1, Math.round(sample)));
      slider.value = String(state.sample);
      readout.textContent = `sample ${state.sample.toLocaleString()} / ${(data.sample_count - 1).toLocaleString()}`;
      const x = xForSample(state.sample);
      document.querySelectorAll(".cursor-line").forEach(line => {
        line.setAttribute("x1", x.toFixed(2));
        line.setAttribute("x2", x.toFixed(2));
      });
    }
    function selectAlert(index, jump) {
      if (!data.alerts.length) return;
      state.selectedIndex = (index + data.alerts.length) % data.alerts.length;
      if (jump) updateSample(data.alerts[state.selectedIndex].start);
      renderTimeline();
      renderInspector();
    }
    function setPlaying(value) {
      state.playing = value;
      playBtn.textContent = value ? "Pause" : "Play";
      if (state.timer) {
        clearInterval(state.timer);
        state.timer = null;
      }
      if (value) {
        state.timer = setInterval(() => {
          const next = state.sample + Number(speedSelect.value || 50);
          if (next >= data.sample_count - 1) {
            updateSample(data.sample_count - 1);
            setPlaying(false);
          } else {
            updateSample(next);
          }
        }, 50);
      }
    }
    playBtn.addEventListener("click", () => setPlaying(!state.playing));
    document.getElementById("resetBtn").addEventListener("click", () => updateSample(0));
    document.getElementById("prevAlertBtn").addEventListener("click", () => selectAlert(state.selectedIndex - 1, true));
    document.getElementById("nextAlertBtn").addEventListener("click", () => selectAlert(state.selectedIndex + 1, true));
    slider.addEventListener("input", event => updateSample(Number(event.target.value)));
    renderMetrics();
    renderCharts();
    renderTimeline();
    renderInspector();
    renderArena();
    updateSample(data.alerts.length ? data.alerts[0].start : 0);
  </script>
</body>
</html>
"""
    path.write_text(html.replace("__DATA__", data_json), encoding="utf-8")


def _write_replay_json(
    path: Path,
    dataset: str,
    replay_speed: float,
    labels: np.ndarray,
    metrics: dict[str, Any],
    channels: list[str],
    evidence: list[dict[str, Any]],
    root_causes: list[dict[str, Any]],
) -> None:
    root_by_id = {row["alert_id"]: row for row in root_causes}
    alerts = []
    for row in evidence:
        root = root_by_id.get(row["alert_id"], {})
        alerts.append(
            {
                "alert_id": row["alert_id"],
                "announce_at_sample": row["event"]["start"],
                "clear_at_sample": row["event"]["end"],
                "severity": row["triage"]["severity"],
                "confidence": row["triage"]["confidence"],
                "primary_channel": row["event"]["primary_channel"],
                "leading_channel": root.get("leading_channel", row["event"]["primary_channel"]),
                "hypothesis": root.get("hypothesis", ""),
            }
        )
    payload = {
        "dataset": dataset,
        "sample_count": int(len(labels)),
        "full_stream_truth_event_count": len(_truth_intervals(labels)),
        "evaluation_truth_event_count": int(metrics.get("truth_events", 0)),
        "replay_speed_samples_per_second": replay_speed,
        "channels": channels,
        "alerts": alerts,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _discover_benchmark_rows(dataset: str, current_output: Path) -> list[dict[str, Any]]:
    candidates = [current_output, *(ARTIFACTS / "system").glob("*")]
    rows = []
    seen = set()
    for output_dir in candidates:
        run_config_path = output_dir / "run_config.json"
        metrics_path = output_dir / "metrics.json"
        if not run_config_path.exists() or not metrics_path.exists():
            continue
        key = str(output_dir.resolve())
        if key in seen:
            continue
        seen.add(key)
        run_config = _load_json(run_config_path)
        if str(run_config.get("dataset", "")).upper() != dataset:
            continue
        metrics = _load_json(metrics_path)
        summary = run_config.get("summary_metrics", {})
        name = output_dir.name
        if output_dir.resolve() == current_output.resolve():
            name = "current_mission_run"
        elif any(row["name"] == name for row in rows):
            name = f"{output_dir.parent.name}/{name}"
        rows.append(
            {
                "name": name,
                "mean_precision": float(summary.get("mean_precision", metrics.get("precision", 0.0))),
                "mean_recall": float(summary.get("mean_recall", metrics.get("recall", 0.0))),
                "mean_f1": float(summary.get("mean_f1", metrics.get("f1", 0.0))),
                "best_f1": float(summary.get("best_f1", metrics.get("f1", 0.0))),
                "best_precision": float(metrics.get("precision", 0.0)),
                "best_recall": float(metrics.get("recall", 0.0)),
                "alerts": int(metrics.get("predicted_events", 0)),
                "latency": metrics.get("median_detection_latency_samples"),
                "seconds": float(run_config.get("total_seconds", 0.0)),
            }
        )
    return sorted(rows, key=lambda row: (row["mean_f1"], row["best_f1"]), reverse=True)


def _write_benchmark_arena(path: Path, dataset: str, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Benchmark Arena",
        "",
        f"Dataset: `{dataset}`",
        "",
        "| Rank | Run | Mean P | Mean R | Mean F1 | Best F1 | Best P | Best R | Alerts | Latency | Seconds |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | {row['name']} | {row['mean_precision']:.4f} | {row['mean_recall']:.4f} | "
            f"{row['mean_f1']:.4f} | {row['best_f1']:.4f} | {row['best_precision']:.4f} | "
            f"{row['best_recall']:.4f} | {row['alerts']} | {row['latency']} | {row['seconds']:.1f} |"
        )
    lines.extend(
        [
            "",
            "The arena intentionally reports event-level alert quality, not only point-level anomaly scores.",
            "That makes false-alert burden and operator usefulness visible.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_copilot_report(
    path: Path,
    dataset: str,
    config_path: Path,
    output_dir: Path,
    metrics: dict[str, Any],
    evidence: list[dict[str, Any]],
    root_causes: list[dict[str, Any]],
    arena_rows: list[dict[str, Any]],
) -> None:
    best_arena = arena_rows[0] if arena_rows else None
    lines = [
        "# Mission Control Copilot Report",
        "",
        "## Executive Verdict",
        "",
        (
            f"The `{dataset}` telemetry stream was replayed as a mission-control anomaly triage scenario. "
            f"The system promoted {metrics['predicted_events']} mission alerts from {metrics['truth_events']} expert-labeled events "
            f"with precision `{metrics['precision']}`, recall `{metrics['recall']}`, and F1 `{metrics['f1']}`."
        ),
        "",
        "## Reproducible Command",
        "",
        "```bash",
        f"python run_mission_demo.py --dataset {dataset} --config {config_path.relative_to(ROOT)} --output-dir {output_dir.relative_to(ROOT)}",
        "```",
        "",
        "## Operator Artifacts",
        "",
        f"- Portfolio showcase: `{(output_dir / 'portfolio_showcase.html').relative_to(ROOT)}`",
        f"- Interactive app: `{(output_dir / 'mission_control_app.html').relative_to(ROOT)}`",
        f"- Dashboard: `{(output_dir / 'mission_control_dashboard.html').relative_to(ROOT)}`",
        f"- Portfolio case study: `{(output_dir / 'portfolio_case_study.md').relative_to(ROOT)}`",
        f"- Replay JSON: `{(output_dir / 'mission_replay.json').relative_to(ROOT)}`",
        f"- Alert evidence: `{(output_dir / 'alert_evidence.json').relative_to(ROOT)}`",
        f"- Benchmark arena: `{(output_dir / 'benchmark_arena.md').relative_to(ROOT)}`",
        "",
        "## Root-Cause Hypotheses",
        "",
    ]
    if not root_causes:
        lines.append("No alerts were promoted.")
    for row in root_causes:
        lines.extend(
            [
                f"### {row['alert_id']}",
                "",
                row["hypothesis"],
                "",
                "| Channel | Detector Max | Peak Robust Z | First Crossing |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for channel_row in row["channel_rows"]:
            lines.append(
                f"| {channel_row['channel']} | {channel_row['detector_max']:.4f} | "
                f"{channel_row['peak_z']} | {_format_crossing(channel_row['first_crossing'])} |"
            )
        lines.append("")

    lines.extend(["## Benchmark Position", ""])
    if best_arena:
        lines.append(
            f"Best cached `{dataset}` run in the local arena is `{best_arena['name']}` "
            f"with mean F1 `{best_arena['mean_f1']:.4f}` and best F1 `{best_arena['best_f1']:.4f}`."
        )
    else:
        lines.append("No cached benchmark rows were found.")
    lines.extend(
        [
            "",
            "## Why This Is More Than a Detector",
            "",
            "- It uses real spacecraft/rover telemetry arrays, not only synthetic examples.",
            "- It promotes event-level mission alerts rather than isolated point flags.",
            "- It attaches detector evidence, channel evidence, temporal context, and root-cause hypotheses to each alert.",
            "- It writes reproducible artifacts that can be inspected without rerunning the model.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_portfolio_case_study(
    path: Path,
    dataset: str,
    config_path: Path,
    output_dir: Path,
    metrics: dict[str, Any],
    evidence: list[dict[str, Any]],
    arena_rows: list[dict[str, Any]],
) -> None:
    best = arena_rows[0] if arena_rows else None
    lines = [
        "# Portfolio Case Study: Mission Control Copilot",
        "",
        "## Project Summary",
        "",
        (
            "Built an end-to-end anomaly intelligence workflow for NASA/JPL spacecraft telemetry. "
            "The system converts multivariate time-series detector scores into event-level mission alerts, "
            "then serves the result through an interactive browser demo with explainable evidence."
        ),
        "",
        "## Why It Fits Data and Web Science",
        "",
        "- Data science: multivariate time-series anomaly detection, feature engineering, event-level evaluation, and ablation-style benchmarking.",
        "- Web science: browser-ready data product, interactive telemetry replay, human-readable evidence, and reproducible artifact publishing.",
        "- Research maturity: the benchmark arena records negative results instead of hiding them.",
        "",
        "## Reproducible Demo",
        "",
        "```bash",
        f"python run_mission_demo.py --dataset {dataset} --config {config_path.relative_to(ROOT)} --output-dir {output_dir.relative_to(ROOT)}",
        "```",
        "",
        "## Main Artifacts",
        "",
        f"- Portfolio showcase: `{(output_dir / 'portfolio_showcase.html').relative_to(ROOT)}`",
        f"- Interactive app: `{(output_dir / 'mission_control_app.html').relative_to(ROOT)}`",
        f"- Static dashboard: `{(output_dir / 'mission_control_dashboard.html').relative_to(ROOT)}`",
        f"- Copilot report: `{(output_dir / 'mission_copilot_report.md').relative_to(ROOT)}`",
        f"- Benchmark arena: `{(output_dir / 'benchmark_arena.md').relative_to(ROOT)}`",
        f"- Replay JSON: `{(output_dir / 'mission_replay.json').relative_to(ROOT)}`",
        "",
        "## Current Result",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Precision | {metrics['precision']} |",
        f"| Recall | {metrics['recall']} |",
        f"| F1 | {metrics['f1']} |",
        f"| Truth events | {metrics['truth_events']} |",
        f"| Promoted alerts | {metrics['predicted_events']} |",
        f"| Median detection latency | {metrics['median_detection_latency_samples']} |",
        "",
        "## Architecture",
        "",
        "```text",
        "NASA/JPL telemetry arrays",
        "-> score engines: SPARTAN, Matrix Profile, Isolation Forest, raw robust score, optional k-Shape/DL",
        "-> candidate event pool",
        "-> event-level feature extraction",
        "-> Random Forest triage model",
        "-> evidence builder",
        "-> interactive web replay + copilot report + benchmark arena",
        "```",
        "",
        "## Alert Evidence",
        "",
        f"The demo generated `{len(evidence)}` promoted mission alerts. Each alert includes detector support, channel evidence, severity, confidence, temporal context, and a conservative root-cause hypothesis.",
        "",
        "## Benchmark Position",
        "",
    ]
    if best:
        lines.append(
            f"The top local benchmark row is `{best['name']}` with mean F1 `{best['mean_f1']:.4f}` and best F1 `{best['best_f1']:.4f}`."
        )
    else:
        lines.append("No benchmark rows were available.")
    lines.extend(
        [
            "",
            "## Portfolio Talking Points",
            "",
            "- I treated the task as an operational data product, not just a model-training notebook.",
            "- I used event-level metrics because spacecraft operators care about alert burden and detection latency.",
            "- I kept experimental DL/k-Shape branches in the benchmark arena even when they did not win, making the conclusion defensible.",
            "- I generated a self-contained HTML app so the result can be inspected without a Python environment.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_portfolio_showcase(
    path: Path,
    dataset: str,
    metrics: dict[str, Any],
    evidence: list[dict[str, Any]],
    arena_rows: list[dict[str, Any]],
) -> None:
    best = arena_rows[0] if arena_rows else None
    alert_cards = []
    for row in evidence[:4]:
        event = row["event"]
        triage = row["triage"]
        detectors = ", ".join(triage["supporting_detectors"]) or "none"
        alert_cards.append(
            f"""
            <article class="alert-card">
              <div class="alert-top">
                <strong>{escape(row['alert_id'])}</strong>
                <span class="severity {escape(triage['severity'])}">{escape(triage['severity'])}</span>
              </div>
              <p>Samples {event['start']} to {event['end']} | {event['duration']} samples</p>
              <p>Primary channel: <strong>{escape(event['primary_channel'])}</strong></p>
              <p>Supporting detectors: {escape(detectors)}</p>
            </article>
            """
        )

    arena_rows_html = []
    for idx, row in enumerate(arena_rows[:6], start=1):
        arena_rows_html.append(
            f"<tr><td>{idx}</td><td>{escape(row['name'])}</td><td>{row['mean_f1']:.4f}</td>"
            f"<td>{row['best_f1']:.4f}</td><td>{row['alerts']}</td></tr>"
        )

    best_text = "No benchmark rows available."
    if best:
        best_text = (
            f"Best local run: {escape(best['name'])} with mean F1 {best['mean_f1']:.4f} "
            f"and best F1 {best['best_f1']:.4f}."
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Portfolio Showcase - Mission Control Copilot</title>
  <style>
    :root {{
      --ink: #182331;
      --muted: #5f6f80;
      --line: #d8e0ea;
      --panel: #ffffff;
      --page: #f2f5f8;
      --dark: #15191f;
      --accent: #0f766e;
      --blue: #2563eb;
      --red: #b42318;
      --amber: #b7791f;
      --slate: #475569;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      color: var(--ink);
      background: var(--page);
    }}
    header {{
      background: var(--dark);
      color: #fff;
      border-bottom: 4px solid var(--accent);
      padding: 26px 28px 22px;
    }}
    .hero {{
      max-width: 1180px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: minmax(0, 1fr) 360px;
      gap: 24px;
      align-items: end;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 34px;
      letter-spacing: 0;
    }}
    header p {{
      margin: 0;
      max-width: 820px;
      color: #c8d1dc;
      line-height: 1.45;
    }}
    .hero-actions {{
      display: grid;
      gap: 8px;
    }}
    .hero-actions a {{
      display: block;
      text-decoration: none;
      color: var(--ink);
      background: #fff;
      border-radius: 8px;
      padding: 10px 12px;
      border: 1px solid #e4ebf2;
      font-weight: 700;
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 18px;
    }}
    section {{
      margin-bottom: 16px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(6, minmax(120px, 1fr));
      gap: 10px;
    }}
    .metric, .panel, .alert-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    .metric {{
      padding: 12px;
    }}
    .metric span {{
      display: block;
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
    }}
    .metric strong {{
      display: block;
      margin-top: 5px;
      font-size: 24px;
    }}
    .panel {{
      padding: 16px;
    }}
    .panel h2 {{
      margin: 0 0 10px;
      font-size: 18px;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(320px, 0.75fr);
      gap: 12px;
    }}
    .artifact-grid, .alert-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 10px;
    }}
    .artifact-grid a {{
      display: block;
      min-height: 72px;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      text-decoration: none;
      color: var(--ink);
      background: #fbfcfe;
    }}
    .artifact-grid strong {{
      display: block;
      margin-bottom: 5px;
    }}
    .artifact-grid span {{
      color: var(--muted);
      font-size: 13px;
      line-height: 1.35;
    }}
    .architecture {{
      margin: 0;
      padding: 14px;
      background: #0f172a;
      color: #e2e8f0;
      border-radius: 8px;
      overflow-x: auto;
      line-height: 1.55;
    }}
    .alert-card {{
      padding: 12px;
    }}
    .alert-top {{
      display: flex;
      justify-content: space-between;
      gap: 8px;
      align-items: center;
      margin-bottom: 8px;
    }}
    .alert-card p {{
      margin: 5px 0;
      color: var(--muted);
      font-size: 13px;
    }}
    .severity {{
      color: #fff;
      padding: 3px 7px;
      border-radius: 6px;
      font-size: 12px;
    }}
    .critical {{ background: var(--red); }}
    .warning {{ background: var(--amber); }}
    .watch {{ background: var(--slate); }}
    .advisory {{ background: var(--accent); }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid #e6ebf2;
      text-align: left;
      padding: 8px 6px;
    }}
    th {{
      color: var(--muted);
    }}
    .pitch {{
      line-height: 1.55;
      margin: 0;
    }}
    @media (max-width: 900px) {{
      .hero, .grid-2, .metrics {{
        grid-template-columns: 1fr;
      }}
      h1 {{
        font-size: 28px;
      }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="hero">
      <div>
        <h1>Mission Control Copilot</h1>
        <p>End-to-end anomaly intelligence for real NASA/JPL {escape(dataset)} telemetry: event-level triage, explainable alert evidence, benchmark positioning, and a self-contained interactive web demo.</p>
      </div>
      <nav class="hero-actions" aria-label="Primary artifacts">
        <a href="mission_control_app.html">Open Interactive Demo</a>
        <a href="portfolio_case_study.md">Read Case Study</a>
        <a href="benchmark_arena.md">View Benchmark Arena</a>
      </nav>
    </div>
  </header>
  <main>
    <section class="metrics">
      <div class="metric"><span>Precision</span><strong>{metrics['precision']}</strong></div>
      <div class="metric"><span>Recall</span><strong>{metrics['recall']}</strong></div>
      <div class="metric"><span>F1</span><strong>{metrics['f1']}</strong></div>
      <div class="metric"><span>Truth Events</span><strong>{metrics['truth_events']}</strong></div>
      <div class="metric"><span>Mission Alerts</span><strong>{metrics['predicted_events']}</strong></div>
      <div class="metric"><span>Latency</span><strong>{metrics['median_detection_latency_samples']}</strong></div>
    </section>
    <section class="grid-2">
      <article class="panel">
        <h2>Architecture</h2>
        <pre class="architecture">NASA/JPL telemetry arrays
-> SPARTAN, Matrix Profile, Isolation Forest, raw robust score
-> candidate event pool
-> event-level feature extraction
-> Random Forest triage
-> evidence builder
-> interactive web replay + reports + benchmark arena</pre>
      </article>
      <article class="panel">
        <h2>Two-Minute Pitch</h2>
        <p class="pitch">This project treats anomaly detection as an operational data product. It does not only output anomaly flags; it promotes mission alerts, explains detector and channel evidence, shows benchmark tradeoffs, and packages the result as an inspectable web experience.</p>
      </article>
    </section>
    <section class="panel">
      <h2>What To Open First</h2>
      <div class="artifact-grid">
        <a href="mission_control_app.html"><strong>Interactive app</strong><span>Replay telemetry, jump between alerts, inspect detector and channel evidence.</span></a>
        <a href="mission_copilot_report.md"><strong>Copilot report</strong><span>Operator-style summary with root-cause hypotheses and evidence tables.</span></a>
        <a href="portfolio_case_study.md"><strong>Portfolio case study</strong><span>Concise explanation for applications, interviews, and GitHub.</span></a>
        <a href="benchmark_arena.md"><strong>Benchmark arena</strong><span>Event-level ranking including experimental branches and negative results.</span></a>
      </div>
    </section>
    <section class="panel">
      <h2>Representative Alerts</h2>
      <div class="alert-grid">{''.join(alert_cards)}</div>
    </section>
    <section class="panel">
      <h2>Benchmark Snapshot</h2>
      <p>{best_text}</p>
      <table>
        <thead><tr><th>Rank</th><th>Run</th><th>Mean F1</th><th>Best F1</th><th>Alerts</th></tr></thead>
        <tbody>{''.join(arena_rows_html)}</tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    dataset = args.dataset.upper()
    config_path = args.config or DEFAULT_CONFIGS[dataset]
    config_path = config_path if config_path.is_absolute() else ROOT / config_path
    output_dir = args.output_dir or (ARTIFACTS / "mission_control" / dataset)
    output_dir = output_dir if output_dir.is_absolute() else ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    if not args.skip_system_run:
        _run_system(config_path, output_dir)

    run_config = _load_json(output_dir / "run_config.json")
    config = run_config["config"]
    metrics = _load_json(output_dir / "metrics.json")
    predictions = _read_predictions(output_dir / "detected_anomalies.csv")
    evidence = _load_json(output_dir / "alert_evidence.json")
    train, test, labels = _load_benchmark_arrays(args.data_dir, dataset, config)
    channels = list(run_config["channels"])
    selected = _channel_indices(channels)
    train_selected = train[:, selected]
    test_selected = test[:, selected]
    root_causes = _root_cause_rows(evidence, train_selected, test_selected, channels)
    arena_rows = _discover_benchmark_rows(dataset, output_dir)

    _write_dashboard(
        output_dir / "mission_control_dashboard.html",
        dataset,
        metrics,
        test_selected,
        labels,
        channels,
        predictions,
        evidence,
        root_causes,
        args.dashboard_points,
    )
    _write_interactive_app(
        output_dir / "mission_control_app.html",
        dataset,
        metrics,
        test_selected,
        labels,
        channels,
        evidence,
        root_causes,
        arena_rows,
        args.replay_speed,
        args.dashboard_points,
    )
    _write_replay_json(output_dir / "mission_replay.json", dataset, args.replay_speed, labels, metrics, channels, evidence, root_causes)
    _write_benchmark_arena(output_dir / "benchmark_arena.md", dataset, arena_rows)
    _write_copilot_report(output_dir / "mission_copilot_report.md", dataset, config_path, output_dir, metrics, evidence, root_causes, arena_rows)
    _write_portfolio_case_study(output_dir / "portfolio_case_study.md", dataset, config_path, output_dir, metrics, evidence, arena_rows)
    _write_portfolio_showcase(output_dir / "portfolio_showcase.html", dataset, metrics, evidence, arena_rows)

    print(f"Mission Control Copilot complete for {dataset}")
    print(f"Output: {output_dir}")
    print(f"Portfolio showcase: {output_dir / 'portfolio_showcase.html'}")
    print(f"Interactive app: {output_dir / 'mission_control_app.html'}")
    print(f"Dashboard: {output_dir / 'mission_control_dashboard.html'}")
    print(f"Report: {output_dir / 'mission_copilot_report.md'}")
    print(f"Portfolio case study: {output_dir / 'portfolio_case_study.md'}")
    print(f"Benchmark arena: {output_dir / 'benchmark_arena.md'}")
    print(f"Elapsed seconds: {time.time() - started:.1f}")


if __name__ == "__main__":
    main()
