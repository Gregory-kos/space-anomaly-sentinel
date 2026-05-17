from html import escape
from pathlib import Path

from .generate_demo_data import CHANNELS


def _scale(value: float, low: float, high: float, height: int) -> float:
    if abs(high - low) < 1e-9:
        return height / 2
    return height - ((value - low) / (high - low)) * height


def _polyline(rows: list[dict[str, str | float | int]], channel: str, width: int, height: int) -> str:
    values = [float(row[channel]) for row in rows]
    low = min(values)
    high = max(values)
    step = width / max(1, len(values) - 1)
    points = [
        f"{idx * step:.2f},{_scale(value, low, high, height):.2f}"
        for idx, value in enumerate(values)
    ]
    return " ".join(points)


def _event_rects(events: list[dict[str, int | float | str]], total: int, width: int, height: int) -> str:
    rects: list[str] = []
    for event in events:
        start = int(event["start"])
        end = int(event["end"])
        x = start / total * width
        w = max(2, (end - start + 1) / total * width)
        rects.append(f'<rect x="{x:.2f}" y="0" width="{w:.2f}" height="{height}" class="event" />')
    return "\n".join(rects)


def _channel_card(
    rows: list[dict[str, str | float | int]],
    events: list[dict[str, int | float | str]],
    channel: str,
) -> str:
    width = 900
    height = 130
    return f"""
    <section class="panel">
      <div class="panel-head">
        <h2>{escape(channel.replace('_', ' ').title())}</h2>
      </div>
      <svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(channel)} telemetry">
        {_event_rects(events, len(rows), width, height)}
        <polyline points="{_polyline(rows, channel, width, height)}" />
      </svg>
    </section>
    """


def write_dashboard(
    path: Path,
    rows: list[dict[str, str | float | int]],
    predictions: list[dict[str, int | float | str]],
    metrics: dict[str, float | int | None],
    channels: list[str] | None = None,
) -> None:
    channel_names = channels or CHANNELS
    cards = "\n".join(_channel_card(rows, predictions, channel) for channel in channel_names)
    event_rows = "\n".join(
        "<tr>"
        f"<td>{event['start']}</td>"
        f"<td>{event['end']}</td>"
        f"<td>{event['duration']}</td>"
        f"<td>{escape(str(event['primary_channel']))}</td>"
        f"<td>{event['max_score']}</td>"
        "</tr>"
        for event in predictions
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Space Anomaly Sentinel Dashboard</title>
  <style>
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      color: #17202a;
      background: #f5f7fb;
    }}
    header {{
      background: #101820;
      color: white;
      padding: 24px 32px;
    }}
    header h1 {{
      margin: 0 0 8px;
      font-size: 28px;
      letter-spacing: 0;
    }}
    header p {{
      margin: 0;
      color: #c7d1dc;
    }}
    main {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 24px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .metric, .panel {{
      background: white;
      border: 1px solid #d9e0e8;
      border-radius: 8px;
      box-shadow: 0 1px 2px rgba(16, 24, 32, 0.05);
    }}
    .metric {{
      padding: 14px 16px;
    }}
    .metric strong {{
      display: block;
      font-size: 24px;
      margin-top: 4px;
    }}
    .metric span {{
      color: #536271;
      font-size: 13px;
    }}
    .panel {{
      padding: 16px;
      margin-bottom: 14px;
    }}
    .panel h2 {{
      font-size: 16px;
      margin: 0 0 12px;
    }}
    svg {{
      width: 100%;
      height: auto;
      background: #fbfcfe;
      border: 1px solid #e6ebf0;
    }}
    polyline {{
      fill: none;
      stroke: #20639b;
      stroke-width: 2;
    }}
    .event {{
      fill: rgba(220, 53, 69, 0.18);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      border-bottom: 1px solid #e3e8ee;
      padding: 9px 8px;
      text-align: left;
    }}
    th {{
      color: #536271;
    }}
  </style>
</head>
<body>
  <header>
    <h1>Space Anomaly Sentinel</h1>
    <p>Telemetry anomaly detection for spacecraft, rovers, and long-duration mission systems.</p>
  </header>
  <main>
    <section class="metrics">
      <div class="metric"><span>Precision</span><strong>{metrics['precision']}</strong></div>
      <div class="metric"><span>Recall</span><strong>{metrics['recall']}</strong></div>
      <div class="metric"><span>F1</span><strong>{metrics['f1']}</strong></div>
      <div class="metric"><span>Latency</span><strong>{metrics['median_detection_latency_samples']}</strong></div>
    </section>
    {cards}
    <section class="panel">
      <h2>Detected Mission Events</h2>
      <table>
        <thead><tr><th>Start</th><th>End</th><th>Duration</th><th>Primary Channel</th><th>Max Score</th></tr></thead>
        <tbody>{event_rows}</tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
