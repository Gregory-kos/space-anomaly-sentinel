from dataclasses import dataclass
from statistics import median

from .generate_demo_data import CHANNELS


@dataclass(frozen=True)
class DetectorConfig:
    window: int = 72
    min_event_length: int = 4
    merge_gap: int = 5
    severity_threshold: float = 7.5
    channel_threshold: float = 4.0


def _mad(values: list[float], center: float) -> float:
    deviations = [abs(value - center) for value in values]
    return median(deviations) if deviations else 0.0


def _robust_z(value: float, history: list[float]) -> float:
    if len(history) < 12:
        return 0.0
    center = median(history)
    spread = _mad(history, center)
    if spread < 1e-9:
        return 0.0
    return abs(value - center) / (1.4826 * spread)


def _level_shift_score(value: float, history: list[float], window: int) -> float:
    if len(history) < 48:
        return 0.0
    recent = history[-12:] + [value]
    baseline = history[:-24][-window:]
    if len(baseline) < 24:
        return 0.0
    center = median(baseline)
    spread = _mad(baseline, center)
    if spread < 1e-9:
        return 0.0
    return abs(median(recent) - center) / (1.4826 * spread)


def _group_flags(flags: list[bool], config: DetectorConfig) -> list[dict[str, int | float | str]]:
    raw_events: list[tuple[int, int]] = []
    start: int | None = None

    for idx, flagged in enumerate(flags):
        if flagged and start is None:
            start = idx
        elif not flagged and start is not None:
            raw_events.append((start, idx - 1))
            start = None
    if start is not None:
        raw_events.append((start, len(flags) - 1))

    merged: list[tuple[int, int]] = []
    for event_start, event_end in raw_events:
        if not merged or event_start - merged[-1][1] > config.merge_gap:
            merged.append((event_start, event_end))
        else:
            previous_start, _ = merged[-1]
            merged[-1] = (previous_start, event_end)

    return [
        {"start": start, "end": end, "duration": end - start + 1}
        for start, end in merged
        if end - start + 1 >= config.min_event_length
    ]


def detect_anomalies(
    rows: list[dict[str, str]], config: DetectorConfig, channels: list[str] | None = None
) -> tuple[list[dict[str, int | float | str]], list[dict[str, str | float | int]]]:
    channel_names = channels or CHANNELS
    histories: dict[str, list[float]] = {channel: [] for channel in channel_names}
    previous: dict[str, float] = {}
    flags: list[bool] = []
    scored_rows: list[dict[str, str | float | int]] = []

    for idx, row in enumerate(rows):
        channel_scores: dict[str, float] = {}
        rate_scores: dict[str, float] = {}
        shift_scores: dict[str, float] = {}

        for channel in channel_names:
            value = float(row[channel])
            history = histories[channel][-config.window :]
            channel_scores[channel] = _robust_z(value, history)
            shift_scores[channel] = _level_shift_score(value, histories[channel], config.window)

            if channel in previous:
                diffs = [
                    abs(histories[channel][i] - histories[channel][i - 1])
                    for i in range(1, len(histories[channel]))
                ][-config.window :]
                rate_scores[channel] = _robust_z(abs(value - previous[channel]), diffs)
            else:
                rate_scores[channel] = 0.0

        top_channels = sorted(channel_scores.items(), key=lambda item: item[1], reverse=True)[:3]
        top_rates = sorted(rate_scores.items(), key=lambda item: item[1], reverse=True)[:2]
        top_shifts = sorted(shift_scores.items(), key=lambda item: item[1], reverse=True)[:2]
        severity = (
            sum(score for _, score in top_channels)
            + 0.45 * sum(score for _, score in top_rates)
            + 1.35 * sum(score for _, score in top_shifts)
        )
        flagged = idx >= config.window and (
            severity >= config.severity_threshold
            or top_channels[0][1] >= config.channel_threshold
            or top_shifts[0][1] >= 6.0
        )
        flags.append(flagged)

        scored = dict(row)
        scored["score"] = round(severity, 4)
        scored["predicted_anomaly"] = 1 if flagged else 0
        top_driver = max(channel_names, key=lambda channel: max(channel_scores[channel], shift_scores[channel]))
        scored["top_channel"] = top_driver
        scored["top_channel_score"] = round(max(channel_scores[top_driver], shift_scores[top_driver]), 4)
        scored_rows.append(scored)

        for channel in channel_names:
            value = float(row[channel])
            histories[channel].append(value)
            previous[channel] = value

    events = _group_flags(flags, config)
    for event in events:
        start = int(event["start"])
        end = int(event["end"])
        window = scored_rows[start : end + 1]
        event["max_score"] = round(max(float(item["score"]) for item in window), 4)
        event["primary_channel"] = max(
            channel_names,
            key=lambda channel: sum(1 for item in window if item["top_channel"] == channel),
        )
    return events, scored_rows
