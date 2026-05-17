import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from tslearn.clustering import KShape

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


def _pad_window_scores(scores: np.ndarray, n_samples: int, window_size: int) -> np.ndarray:
    left = int(np.ceil((window_size - 1) / 2))
    right = n_samples - len(scores) - left
    padded = np.array([scores[0]] * left + list(scores) + [scores[-1]] * max(0, right))
    return padded[:n_samples]


def _score_channel(
    train_series: np.ndarray,
    test_series: np.ndarray,
    window_size: int,
    max_reference_windows: int,
    n_clusters: int,
    distance_batch_size: int,
) -> np.ndarray:
    reference = _sample_windows(train_series, window_size, max_reference_windows)
    if len(reference) < 2:
        return np.zeros(len(test_series), dtype=float)
    if len(reference) < n_clusters:
        n_clusters = len(reference)

    model = KShape(n_clusters=n_clusters, n_init=1, max_iter=20, random_state=42, verbose=False)
    model.fit(reference[:, :, None])
    centers = model.cluster_centers_.squeeze(axis=2).astype(np.float32)

    test_windows = _zscore_windows(sliding_window_view(test_series.astype(np.float32), window_size))
    window_scores = np.empty(len(test_windows), dtype=np.float32)
    batch_size = max(1, int(distance_batch_size))
    for start in range(0, len(test_windows), batch_size):
        end = min(len(test_windows), start + batch_size)
        diff = test_windows[start:end, None, :] - centers[None, :, :]
        distances = np.sqrt(np.sum(diff * diff, axis=2))
        window_scores[start:end] = distances.min(axis=1)
    return minmax(_pad_window_scores(window_scores, len(test_series), window_size))


def score_kshape_channels(
    train: np.ndarray,
    test: np.ndarray,
    selected_indices: list[int],
    channels: list[str],
    window_size: int = 50,
    max_reference_windows: int = 1500,
    n_clusters: int = 8,
    distance_batch_size: int = 4096,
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
            n_clusters=n_clusters,
            distance_batch_size=distance_batch_size,
        )
        scores.append(score)
        timings[channel] = round(time.time() - started, 3)
    combined = np.max(np.vstack(scores), axis=0)
    return combined, scores, timings
