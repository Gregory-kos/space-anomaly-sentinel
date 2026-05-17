from collections import Counter

from .detector import DetectorConfig, _group_flags


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install numpy first: pip install numpy") from exc
    return np


def detect_numpy_baseline(
    train,
    test,
    channels: list[str],
    config: DetectorConfig,
) -> tuple[list[dict[str, int | float | str]], list[float]]:
    np = _require_numpy()
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)

    center = np.median(train, axis=0)
    mad = np.median(np.abs(train - center), axis=0)
    std = train.std(axis=0)
    scale = np.where(mad > 1e-6, 1.4826 * mad, std)
    scale = np.where(scale < 1e-6, 1.0, scale)
    z = np.clip(np.abs(test - center) / scale, 0.0, 50.0)

    train_diff = np.abs(np.diff(train, axis=0))
    diff_center = np.median(train_diff, axis=0)
    diff_mad = np.median(np.abs(train_diff - diff_center), axis=0)
    diff_std = train_diff.std(axis=0)
    diff_scale = np.where(diff_mad > 1e-6, 1.4826 * diff_mad, diff_std)
    diff_scale = np.where(diff_scale < 1e-6, 1.0, diff_scale)
    test_diff = np.vstack([np.zeros((1, test.shape[1])), np.abs(np.diff(test, axis=0))])
    rate_z = np.clip(np.abs(test_diff - diff_center) / diff_scale, 0.0, 50.0)

    top_count = min(3, test.shape[1])
    rate_count = min(2, test.shape[1])
    top_z = np.partition(z, -top_count, axis=1)[:, -top_count:].sum(axis=1)
    top_rate = np.partition(rate_z, -rate_count, axis=1)[:, -rate_count:].sum(axis=1)
    severity = top_z + 0.45 * top_rate
    max_z = z.max(axis=1)
    primary_idx = np.argmax(np.maximum(z, rate_z), axis=1)
    warm = np.arange(test.shape[0]) >= config.window
    flags = warm & ((severity >= config.severity_threshold) | (max_z >= config.channel_threshold))

    events = _group_flags(flags.tolist(), config)
    for event in events:
        start = int(event["start"])
        end = int(event["end"])
        event["max_score"] = round(float(severity[start : end + 1].max()), 4)
        common_idx = Counter(primary_idx[start : end + 1].tolist()).most_common(1)[0][0]
        event["primary_channel"] = channels[int(common_idx)]

    return events, [float(value) for value in severity]
