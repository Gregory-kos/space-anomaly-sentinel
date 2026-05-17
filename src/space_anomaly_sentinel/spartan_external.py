import importlib.util
from pathlib import Path
from typing import Any


def load_spartan_class(repo_root: Path) -> Any:
    spartan_path = repo_root / "TSB_Symbolic" / "symbolic" / "spartan" / "spartan.py"
    if not spartan_path.exists():
        raise FileNotFoundError(f"SPARTAN source not found: {spartan_path}")

    spec = importlib.util.spec_from_file_location("external_spartan", spartan_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load SPARTAN module from {spartan_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SPARTAN


def minmax(values):
    import numpy as np

    values = np.asarray(values, dtype=float)
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-12:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def _zscore(series):
    import numpy as np

    std = float(series.std())
    if std < 1e-12:
        return np.zeros_like(series)
    return (series - float(series.mean())) / std


def _window_score_from_symbols(symbols, neighbors: int):
    from sklearn.neighbors import NearestNeighbors

    n_neighbors = min(neighbors, max(2, len(symbols) - 1))
    model = NearestNeighbors(n_neighbors=n_neighbors, metric="manhattan")
    model.fit(symbols)
    distances, _ = model.kneighbors(symbols)
    return distances[:, -1]


def _pad_window_scores(scores, n_samples: int, window_size: int):
    import numpy as np

    left = int(np.ceil((window_size - 1) / 2))
    right = n_samples - len(scores) - left
    return np.array([scores[0]] * left + list(scores) + [scores[-1]] * max(0, right))[:n_samples]


def _score_spartan_series(
    SPARTAN,
    series,
    window_size: int,
    word_length: int,
    alphabet_size: int,
    neighbors: int,
):
    import numpy as np

    np.random.seed(42)
    model = SPARTAN(
        alphabet_size=alphabet_size,
        window_size=window_size,
        word_length=word_length,
        binning_method="equi-depth",
        assignment_policy="DAA",
        build_histogram=False,
        downsample=1.0,
        pca_solver="randomized",
    )
    words = model.fit_transform(series.reshape(1, -1))[0].astype(float)
    window_scores = _window_score_from_symbols(words, neighbors)
    return _pad_window_scores(window_scores, len(series), window_size)


def score_spartan_channels(
    test,
    selected_indices: list[int],
    channels: list[str],
    repo_root: Path,
    window_size: int = 100,
    word_length: int = 8,
    alphabet_size: int = 4,
    neighbors: int = 50,
):
    import time
    import numpy as np

    SPARTAN = load_spartan_class(repo_root)
    scores_by_channel = []
    timings = {}

    for source_idx, channel in zip(selected_indices, channels):
        channel_start = time.time()
        series = _zscore(test[:, source_idx])
        scores = _score_spartan_series(
            SPARTAN,
            series,
            window_size=window_size,
            word_length=word_length,
            alphabet_size=alphabet_size,
            neighbors=neighbors,
        )
        scores_by_channel.append(minmax(scores))
        timings[channel] = round(time.time() - channel_start, 3)

    combined = np.max(np.vstack(scores_by_channel), axis=0)
    return combined, scores_by_channel, timings


def score_spartan_channels_chunked(
    test,
    selected_indices: list[int],
    channels: list[str],
    repo_root: Path,
    window_size: int = 100,
    word_length: int = 8,
    alphabet_size: int = 4,
    neighbors: int = 50,
    chunk_size: int = 20000,
):
    import time
    import numpy as np

    if chunk_size <= window_size * 4:
        raise ValueError("chunk_size must be much larger than window_size")

    SPARTAN = load_spartan_class(repo_root)
    n_samples = test.shape[0]
    overlap = window_size
    scores_by_channel = []
    timings = {}

    for source_idx, channel in zip(selected_indices, channels):
        channel_start = time.time()
        series = _zscore(test[:, source_idx])
        output = np.zeros(n_samples, dtype=float)
        counts = np.zeros(n_samples, dtype=float)

        for chunk_start in range(0, n_samples, chunk_size):
            chunk_end = min(n_samples, chunk_start + chunk_size)
            context_start = max(0, chunk_start - overlap)
            context_end = min(n_samples, chunk_end + overlap)
            context = series[context_start:context_end]
            if len(context) <= window_size + 2:
                continue
            context_scores = _score_spartan_series(
                SPARTAN,
                context,
                window_size=window_size,
                word_length=word_length,
                alphabet_size=alphabet_size,
                neighbors=neighbors,
            )
            local_start = chunk_start - context_start
            local_end = local_start + (chunk_end - chunk_start)
            output[chunk_start:chunk_end] += context_scores[local_start:local_end]
            counts[chunk_start:chunk_end] += 1.0

        counts = np.where(counts == 0, 1.0, counts)
        scores_by_channel.append(minmax(output / counts))
        timings[channel] = round(time.time() - channel_start, 3)

    combined = np.max(np.vstack(scores_by_channel), axis=0)
    return combined, scores_by_channel, timings
