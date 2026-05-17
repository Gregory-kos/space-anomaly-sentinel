import numpy as np


def dynamic_threshold_flags(
    score: np.ndarray,
    window: int = 2000,
    k: float = 6.0,
    floor_quantile: float = 0.98,
) -> tuple[np.ndarray, np.ndarray]:
    score = np.asarray(score, dtype=float)
    try:
        import pandas as pd

        series = pd.Series(score)
        center = series.rolling(window=window, min_periods=max(20, window // 10)).median()
        deviation = (series - center).abs()
        spread = deviation.rolling(window=window, min_periods=max(20, window // 10)).median()
        threshold = (center + k * 1.4826 * spread).to_numpy()
    except ImportError:
        threshold = np.full_like(score, np.nan, dtype=float)
        min_periods = max(20, window // 10)
        for idx in range(len(score)):
            start = max(0, idx - window)
            hist = score[start:idx]
            if len(hist) < min_periods:
                continue
            center = float(np.median(hist))
            spread = float(np.median(np.abs(hist - center)))
            threshold[idx] = center + k * 1.4826 * spread

    floor = float(np.quantile(score, floor_quantile))
    threshold = np.where(np.isnan(threshold), floor, np.maximum(threshold, floor))
    return score >= threshold, threshold
