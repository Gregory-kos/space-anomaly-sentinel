import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.neighbors import NearestNeighbors

from .spartan_external import minmax


def _zscore_windows(windows: np.ndarray) -> np.ndarray:
    means = windows.mean(axis=1, keepdims=True)
    stds = windows.std(axis=1, keepdims=True)
    stds = np.where(stds < 1e-9, 1.0, stds)
    return ((windows - means) / stds).astype(np.float32)


def _sample_windows(series: np.ndarray, window_size: int, max_windows: int) -> np.ndarray:
    windows = sliding_window_view(series.astype(float), window_size)
    if len(windows) > max_windows:
        indices = np.linspace(0, len(windows) - 1, max_windows).astype(int)
        windows = windows[indices]
    return _zscore_windows(windows)


def _score_channel(
    train_series: np.ndarray,
    test_series: np.ndarray,
    window_size: int,
    max_reference_windows: int,
    neighbors: int,
) -> np.ndarray:
    reference = _sample_windows(train_series, window_size, max_reference_windows)
    test_windows = _zscore_windows(sliding_window_view(test_series.astype(float), window_size))
    n_neighbors = min(neighbors, len(reference))
    model = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", algorithm="auto")
    model.fit(reference)
    distances, _ = model.kneighbors(test_windows)
    window_scores = distances[:, -1]

    left = int(np.ceil((window_size - 1) / 2))
    right = len(test_series) - len(window_scores) - left
    padded = np.array([window_scores[0]] * left + list(window_scores) + [window_scores[-1]] * max(0, right))
    return minmax(padded[: len(test_series)])


def score_approx_matrix_profile_channels(
    train: np.ndarray,
    test: np.ndarray,
    selected_indices: list[int],
    channels: list[str],
    window_size: int = 100,
    max_reference_windows: int = 5000,
    neighbors: int = 1,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, float]]:
    scores = []
    timings = {}
    for source_idx, channel in zip(selected_indices, channels):
        started = time.time()
        score = _score_channel(
            train[:, source_idx],
            test[:, source_idx],
            window_size=window_size,
            max_reference_windows=max_reference_windows,
            neighbors=neighbors,
        )
        scores.append(score)
        timings[channel] = round(time.time() - started, 3)
    combined = np.max(np.vstack(scores), axis=0)
    return combined, scores, timings
