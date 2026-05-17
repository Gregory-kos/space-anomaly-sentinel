import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

from src.space_anomaly_sentinel.benchmark_dataset import find_benchmark_files
from src.space_anomaly_sentinel.detector import DetectorConfig, _group_flags
from src.space_anomaly_sentinel.dynamic_threshold import dynamic_threshold_flags
from src.space_anomaly_sentinel.evidence import build_alert_evidence, write_alert_evidence, write_mission_alert_report
from src.space_anomaly_sentinel.evaluate import evaluate_binary_labels
from src.space_anomaly_sentinel.fast_detector import detect_numpy_baseline
from src.space_anomaly_sentinel.io_utils import write_json, write_prediction_csv
from src.space_anomaly_sentinel.kshape_score import score_kshape_channels
from src.space_anomaly_sentinel.matrix_profile_approx import score_approx_matrix_profile_channels
from src.space_anomaly_sentinel.spartan_external import minmax, score_spartan_channels, score_spartan_channels_chunked

try:
    from src.space_anomaly_sentinel.dl_forecaster import DLForecaster
    HAS_DL = True
except ImportError:
    HAS_DL = False


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SPARTAN_REPO = ROOT / "external" / "SPARTAN"


BASE_EVENT_SCORE_NAMES = ["spartan", "mp", "iforest", "raw", "kshape"]
BASE_INTERACTION_PAIRS = [
    ("spartan", "mp"),
    ("spartan", "iforest"),
    ("spartan", "raw"),
    ("spartan", "kshape"),
    ("mp", "iforest"),
    ("mp", "kshape"),
    ("iforest", "kshape"),
]
DL_INTERACTION_PAIRS = [
    ("spartan", "dl"),
    ("mp", "dl"),
    ("iforest", "dl"),
]
STACKED_INTERACTION_PAIRS = [
    ("spartan", "stacked"),
    ("mp", "stacked"),
    ("iforest", "stacked"),
    ("raw", "stacked"),
    ("kshape", "stacked"),
    ("dl", "stacked"),
]
SPECIALIST_FEATURE_NAMES = [
    "spike_specialist",
    "drift_specialist",
    "shape_specialist",
    "multivariate_specialist",
    "consensus_specialist",
    "channel_support_specialist",
    "persistence_specialist",
]


def _event_score_names(include_stacked: bool = False, include_dl: bool = False) -> list[str]:
    names = list(BASE_EVENT_SCORE_NAMES)
    if include_dl:
        names.append("dl")
    if include_stacked:
        names.append("stacked")
    return names


def _interaction_pairs(include_stacked: bool = False, include_dl: bool = False) -> list[tuple[str, str]]:
    pairs = list(BASE_INTERACTION_PAIRS)
    if include_dl:
        pairs.extend(DL_INTERACTION_PAIRS)
    if include_stacked:
        pairs.extend(
            pair
            for pair in STACKED_INTERACTION_PAIRS
            if include_dl or "dl" not in pair
        )
    return pairs


def _feature_names(include_stacked: bool = False, include_specialists: bool = False, include_dl: bool = False) -> list[str]:
    score_names = _event_score_names(include_stacked=include_stacked, include_dl=include_dl)
    interaction_pairs = _interaction_pairs(include_stacked=include_stacked, include_dl=include_dl)
    names = ["duration", "duration_ratio", "start_ratio"]
    for score_name in score_names:
        names.extend([f"{score_name}_{stat}" for stat in ["max", "mean", "p90", "slope"]])
        if score_name == "spartan":
            names.append("spartan_compactness")
    names.extend([f"{left}_{right}_interaction" for left, right in interaction_pairs])
    names.extend(["all_score_interaction", "agreement_ratio", "supporting_channels", "pre_event_shift", "post_event_shift"])
    if include_specialists:
        names.extend(SPECIALIST_FEATURE_NAMES)
    return names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the unified mission anomaly detection system.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA / "benchmark")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _selected_channels(train: np.ndarray, test: np.ndarray, max_channels: int, dataset: str) -> tuple[list[int], list[str]]:
    train_sample = train[: min(len(train), 50000)]
    test_sample = test[: min(len(test), 100000)]
    channel_std = train_sample.std(axis=0) + test_sample.std(axis=0)
    selected = [int(idx) for idx in np.argsort(channel_std)[::-1] if channel_std[idx] > 1e-9][:max_channels]
    return selected, [f"{dataset.lower()}_tm_{idx:02d}" for idx in selected]


def _iforest_features(values: np.ndarray) -> np.ndarray:
    delta = np.vstack([np.zeros((1, values.shape[1])), np.diff(values, axis=0)])
    return np.hstack([values, delta, np.abs(delta)]).astype(np.float32)


def _iforest_score(train: np.ndarray, test: np.ndarray, train_samples: int) -> np.ndarray:
    if len(train) > train_samples:
        train = train[:train_samples]
    scaler = RobustScaler()
    train_features = scaler.fit_transform(_iforest_features(train))
    test_features = scaler.transform(_iforest_features(test))
    model = IsolationForest(
        n_estimators=200,
        max_samples=min(8192, len(train_features)),
        contamination=0.02,
        random_state=42,
        n_jobs=1,
    )
    model.fit(train_features)
    return minmax(-model.score_samples(test_features))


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


def _overlaps(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    return any(max(start, truth_start) <= min(end, truth_end) for truth_start, truth_end in intervals)


def _merge_events(events: list[dict[str, int | float | str]], merge_gap: int, min_length: int) -> list[dict[str, int | float | str]]:
    intervals = sorted((int(event["start"]), int(event["end"])) for event in events)
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if not merged or start - merged[-1][1] > merge_gap:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return [
        {"start": start, "end": end, "duration": end - start + 1}
        for start, end in merged
        if end - start + 1 >= min_length
    ]


def _candidate_events(score: np.ndarray, quantile: float, merge_gap: int, min_event_length: int) -> list[dict[str, int | float | str]]:
    return _group_flags(
        (score >= float(np.quantile(score, quantile))).tolist(),
        DetectorConfig(min_event_length=min_event_length, merge_gap=merge_gap),
    )


def _score_is_active(score: np.ndarray) -> bool:
    return bool(len(score) and float(np.max(score)) > 1e-12)


def _build_candidate_events(
    scores: dict[str, np.ndarray],
    candidate_config: dict,
    include_stacked: bool = False,
) -> list[dict[str, int | float | str]]:
    merge_gap = int(candidate_config.get("merge_gap", 50))
    min_event_length = int(candidate_config.get("min_event_length", 10))
    all_candidates = []

    dynamic_config = candidate_config.get("dynamic_threshold", {})
    spartan_score = scores.get("spartan")
    if dynamic_config.get("enabled", True) and spartan_score is not None and _score_is_active(spartan_score):
        spartan_flags, _ = dynamic_threshold_flags(
            spartan_score,
            window=int(dynamic_config.get("window", 1000)),
            k=float(dynamic_config.get("k", 3.0)),
            floor_quantile=float(dynamic_config.get("floor_quantile", 0.9)),
        )
        all_candidates.extend(_group_flags(spartan_flags.tolist(), DetectorConfig(min_event_length=min_event_length, merge_gap=merge_gap)))

    quantile = float(candidate_config.get("score_quantile", 0.9))
    candidate_score_names = ["spartan", "mp", "iforest", "raw"]
    if candidate_config.get("kshape_candidates", False):
        candidate_score_names.append("kshape")
    if include_stacked:
        candidate_score_names.append("stacked")

    for name in candidate_score_names:
        score = scores.get(name)
        if score is not None and _score_is_active(score):
            all_candidates.extend(_candidate_events(score, quantile, merge_gap, min_event_length))
    return _merge_events(all_candidates, merge_gap, min_event_length)


def _slope(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values.astype(float)
    padded = np.pad(values.astype(float), (window - 1, 0), mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def _point_score_features(scores: dict[str, np.ndarray], window: int, include_dl: bool = False) -> np.ndarray:
    rows = []
    active_names = [name for name in _event_score_names(include_dl=include_dl) if name in scores]
    for name in active_names:
        score = scores[name].astype(float)
        delta = np.concatenate([[0.0], np.diff(score)])
        rows.extend([score, np.abs(delta), _rolling_mean(score, window), score * score])
    for left, right in _interaction_pairs(include_dl=include_dl):
        if left in scores and right in scores:
            rows.append(scores[left].astype(float) * scores[right].astype(float))
    return np.vstack(rows).T.astype(np.float32)


def _event_specialist_features(
    spans: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    active_names: list[str],
    duration: int,
    stream_len: int,
    supporting_channels: int,
    channel_count: int,
    pre_shift: float,
    post_shift: float,
) -> list[float]:
    score_max = {name: float(values.max()) for name, values in spans.items()}
    score_mean = {name: float(values.mean()) for name, values in spans.items()}
    score_p90 = {name: float(np.percentile(values, 90)) for name, values in spans.items()}
    score_slope = {name: abs(_slope(values)) for name, values in spans.items()}
    spartan_compactness = score_mean["spartan"] / (score_max["spartan"] + 1e-9)
    short_event = 1.0 - min(duration / 250.0, 1.0)
    sustained_event = min(duration / 1500.0, 1.0)
    channel_ratio = supporting_channels / max(channel_count, 1)

    support_count = 0
    for name in active_names:
        threshold = float(np.quantile(scores[name], 0.9))
        if score_max[name] >= threshold:
            support_count += 1
    detector_support_ratio = support_count / max(len(active_names), 1)

    spike_specialist = _clip01(max(score_max["raw"], score_max["spartan"]) * (1.0 - spartan_compactness) * (0.35 + 0.65 * short_event))
    drift_specialist = _clip01(
        max(score_slope["spartan"], score_slope["raw"], score_slope["iforest"]) * duration
        + abs(pre_shift)
        + 0.5 * abs(post_shift)
        + score_mean["spartan"] * sustained_event
    )
    shape_specialist = _clip01(max(score_p90["mp"], score_p90["kshape"], score_p90["spartan"]))
    multivariate_specialist = _clip01(score_max["iforest"] * (0.55 + 0.45 * channel_ratio))
    consensus_specialist = _clip01(detector_support_ratio)
    channel_support_specialist = _clip01(channel_ratio)
    persistence_specialist = _clip01(sustained_event * max(score_mean["spartan"], score_mean["mp"], score_mean["iforest"], score_mean["raw"]))

    return [
        spike_specialist,
        drift_specialist,
        shape_specialist,
        multivariate_specialist,
        consensus_specialist,
        channel_support_specialist,
        persistence_specialist,
    ]


def _score_stacker_score(
    scores: dict[str, np.ndarray],
    labels: np.ndarray,
    split_time: int,
    config: dict,
    include_dl: bool = False,
) -> tuple[np.ndarray, dict[str, int | bool | str]]:
    features = _point_score_features(scores, int(config.get("feature_window", 75)), include_dl=include_dl)
    train_labels = labels[:split_time]
    positive = np.flatnonzero(train_labels == 1)
    negative = np.flatnonzero(train_labels == 0)
    if len(positive) == 0 or len(negative) == 0:
        return np.zeros(len(labels)), {"valid": False, "reason": "missing positive or negative timestamp labels"}

    rng = np.random.default_rng(int(config.get("random_state", 42)))
    max_positive = int(config.get("max_positive_samples", 20000))
    if len(positive) > max_positive:
        positive = rng.choice(positive, size=max_positive, replace=False)
    negative_ratio = int(config.get("negative_ratio", 4))
    max_negative = int(config.get("max_negative_samples", 60000))
    negative_size = min(len(negative), max_negative, max(len(positive) * negative_ratio, 1))
    negative = rng.choice(negative, size=negative_size, replace=False)

    train_index = np.concatenate([positive, negative])
    rng.shuffle(train_index)
    model = LogisticRegression(
        C=float(config.get("c", 1.0)),
        class_weight="balanced",
        max_iter=int(config.get("max_iter", 1000)),
        random_state=int(config.get("random_state", 42)),
    )
    model.fit(features[train_index], labels[train_index])
    probabilities = model.predict_proba(features)[:, 1]
    return minmax(probabilities), {
        "valid": True,
        "positive_samples": int(len(positive)),
        "negative_samples": int(len(negative)),
        "feature_count": int(features.shape[1]),
        "model": "logistic_regression",
    }


def _event_features(
    events: list[dict[str, int | float | str]],
    labels: np.ndarray,
    channels: list[str],
    channel_scores: list[np.ndarray],
    scores: dict[str, np.ndarray],
    include_stacked: bool = False,
    include_specialists: bool = False,
    include_dl: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, int | float | str]]]:
    truth = _truth_intervals(labels)
    rows = []
    targets = []
    enriched = []
    stream_len = len(labels)
    event_score_names = _event_score_names(include_stacked=include_stacked, include_dl=include_dl)
    interaction_pairs = _interaction_pairs(include_stacked=include_stacked, include_dl=include_dl)

    for event in events:
        start = int(event["start"])
        end = int(event["end"])
        duration = end - start + 1
        spans = {
            name: scores.get(name, np.zeros(stream_len))[start : end + 1]
            for name in event_score_names
        }
        row = [duration, duration / stream_len, start / stream_len]
        for name in event_score_names:
            values = spans[name]
            row.extend([float(values.max()), float(values.mean()), float(np.percentile(values, 90)), _slope(values)])
            if name == "spartan":
                compactness = float(values.mean() / (values.max() + 1e-9))
                row.append(compactness)
        spartan = spans["spartan"]
        active_names = [name for name in event_score_names if name in scores and _score_is_active(scores[name])]
        thresholds = {name: float(np.quantile(scores[name], 0.9)) for name in active_names}
        if active_names:
            agreement = np.mean(
                [
                    all(scores[name][idx] >= thresholds[name] for name in active_names)
                    for idx in range(start, end + 1)
                ]
            )
        else:
            agreement = 0.0
        supporting_channels = sum(float(channel_score[start : end + 1].max()) >= 0.9 for channel_score in channel_scores)
        pre_start = max(0, start - duration)
        post_end = min(stream_len, end + 1 + duration)
        pre = spartan[0:0] if start == 0 else scores["spartan"][pre_start:start]
        post = scores["spartan"][end + 1 : post_end]
        pre_shift = float(spartan.mean() - pre.mean()) if len(pre) else 0.0
        post_shift = float(spartan.mean() - post.mean()) if len(post) else 0.0
        for left, right in interaction_pairs:
            row.append(float((spans[left] * spans[right]).max()))
        if active_names:
            score_stack = np.vstack([spans[name] for name in active_names])
            all_interaction = float(np.prod(score_stack, axis=0).max())
        else:
            all_interaction = 0.0
        row.extend([all_interaction, float(agreement), supporting_channels, pre_shift, post_shift])
        if include_specialists:
            row.extend(
                _event_specialist_features(
                    spans,
                    scores,
                    active_names,
                    duration,
                    stream_len,
                    supporting_channels,
                    len(channels),
                    pre_shift,
                    post_shift,
                )
            )
        rows.append(row)
        targets.append(1 if _overlaps(start, end, truth) else 0)
        per_channel = [float(score[start : end + 1].max()) for score in channel_scores]
        event_out = dict(event)
        event_out["primary_channel"] = channels[int(np.argmax(per_channel))]
        event_out["max_score"] = round(float(spartan.max()), 4)
        enriched.append(event_out)

    return np.asarray(rows, dtype=np.float32), np.asarray(targets, dtype=int), enriched


def _evaluate_split(
    X: np.ndarray,
    y: np.ndarray,
    events: list[dict[str, int | float | str]],
    labels: np.ndarray,
    split_fraction: float,
    thresholds: list[float],
    model_config: dict,
) -> dict:
    if len(events) == 0 or X.ndim != 2 or X.shape[0] == 0:
        return {"valid": False, "split_fraction": split_fraction, "reason": "no candidate events"}
    split_time = int(len(labels) * split_fraction)
    train_mask = np.asarray([int(event["end"]) < split_time for event in events])
    test_mask = ~train_mask
    if len(np.unique(y[train_mask])) < 2 or int(test_mask.sum()) == 0:
        return {"valid": False, "split_fraction": split_fraction, "reason": "missing train classes or test events"}

    model = RandomForestClassifier(
        n_estimators=int(model_config.get("n_estimators", 400)),
        max_depth=model_config.get("max_depth", 5),
        min_samples_leaf=int(model_config.get("min_samples_leaf", 2)),
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X[train_mask], y[train_mask])
    probabilities = model.predict_proba(X)[:, 1]
    test_events = [event for event, keep in zip(events, test_mask) if keep]
    test_probabilities = probabilities[test_mask]
    test_labels = labels[split_time:]

    best = None
    sweep = []
    for threshold in thresholds:
        selected = []
        for event, probability in zip(test_events, test_probabilities):
            if float(probability) >= threshold:
                selected.append(dict(event, max_score=round(float(probability), 4)))
        shifted = [
            {**event, "start": int(event["start"]) - split_time, "end": int(event["end"]) - split_time}
            for event in selected
            if int(event["end"]) >= split_time
        ]
        metrics = evaluate_binary_labels(test_labels.tolist(), shifted)
        result = {"threshold": threshold, "metrics": metrics, "events": selected}
        sweep.append(result)
        if best is None or metrics["f1"] > best["metrics"]["f1"]:
            best = result

    assert best is not None
    return {
        "valid": True,
        "split_fraction": split_fraction,
        "train_events": int(train_mask.sum()),
        "test_events": int(test_mask.sum()),
        "positive_train_events": int(y[train_mask].sum()),
        "positive_test_events": int(y[test_mask].sum()),
        "feature_importances": [round(float(value), 4) for value in model.feature_importances_],
        "best_threshold": best["threshold"],
        "best_metrics": best["metrics"],
        "best_events": best["events"],
        "sweep": [
            {
                "threshold": item["threshold"],
                "f1": item["metrics"]["f1"],
                "precision": item["metrics"]["precision"],
                "recall": item["metrics"]["recall"],
                "predicted_events": item["metrics"]["predicted_events"],
            }
            for item in sweep
        ],
    }


def _evaluate_stacked_split(
    base_scores: dict[str, np.ndarray],
    labels: np.ndarray,
    channels: list[str],
    channel_scores: list[np.ndarray],
    split_fraction: float,
    thresholds: list[float],
    model_config: dict,
    candidate_config: dict,
    stacking_config: dict,
    specialists_config: dict,
    include_dl: bool = False,
) -> dict:
    split_time = int(len(labels) * split_fraction)
    stacked_score, stacker_info = _score_stacker_score(base_scores, labels, split_time, stacking_config, include_dl=include_dl)
    if not stacker_info.get("valid", False):
        return {"valid": False, "split_fraction": split_fraction, "score_stacker": stacker_info}

    scores = dict(base_scores)
    scores["stacked"] = stacked_score
    candidate_events = _build_candidate_events(
        scores,
        candidate_config,
        include_stacked=bool(stacking_config.get("candidate_events", True)),
    )
    X, y, enriched_events = _event_features(
        candidate_events,
        labels,
        channels,
        channel_scores,
        scores,
        include_stacked=True,
        include_specialists=bool(specialists_config.get("enabled", False)),
        include_dl=include_dl,
    )
    result = _evaluate_split(X, y, enriched_events, labels, split_fraction, thresholds, model_config)
    result["candidate_events"] = len(candidate_events)
    result["positive_candidate_events"] = int(y.sum()) if len(y) else 0
    result["score_stacker"] = stacker_info
    result["_scores"] = scores
    return result


def main() -> None:
    args = parse_args()
    config = _load_config(args.config)
    dataset = config["dataset"].upper()
    started = time.time()
    files = find_benchmark_files(args.data_dir / dataset, dataset)
    train = np.load(files["train"])
    test = np.load(files["test"])
    labels = np.load(files["label"]).astype(int).reshape(-1)
    limit_samples = config.get("limit_samples")
    if limit_samples is not None and int(limit_samples) > 0:
        test = test[: int(limit_samples)]
        labels = labels[: int(limit_samples)]

    selected, channels = _selected_channels(train, test, int(config.get("max_channels", 6)), dataset)
    train_selected = train[:, selected]
    test_selected = test[:, selected]
    score_config = config.get("scores", {})
    timings = {}

    if score_config.get("spartan", True):
        if int(config.get("spartan_chunk_size", 0)) > 0:
            spartan_score, channel_scores, spartan_timings = score_spartan_channels_chunked(
                test,
                selected,
                channels,
                SPARTAN_REPO,
                window_size=int(config.get("window_size", 50)),
                chunk_size=int(config.get("spartan_chunk_size", 20000)),
            )
        else:
            spartan_score, channel_scores, spartan_timings = score_spartan_channels(
                test,
                selected,
                channels,
                SPARTAN_REPO,
                window_size=int(config.get("window_size", 50)),
            )
        timings["spartan"] = spartan_timings
        spartan_score = minmax(spartan_score)
    else:
        spartan_score = np.zeros(len(test))
        channel_scores = [np.zeros(len(test)) for _ in channels]

    if score_config.get("matrix_profile", True):
        mp_score, _, mp_timings = score_approx_matrix_profile_channels(
            train,
            test,
            selected,
            channels,
            window_size=int(config.get("window_size", 50)),
            max_reference_windows=int(config.get("matrix_profile", {}).get("reference_windows", 5000)),
        )
        timings["matrix_profile"] = mp_timings
    else:
        mp_score = np.zeros(len(test))

    if score_config.get("iforest", True):
        iforest_score = _iforest_score(train_selected, test_selected, int(config.get("train_samples", 100000)))
    else:
        iforest_score = np.zeros(len(test))

    if score_config.get("raw", True):
        raw_config = DetectorConfig(window=160, min_event_length=10, merge_gap=50, severity_threshold=28.0, channel_threshold=9.0)
        _, raw_score_values = detect_numpy_baseline(train_selected, test_selected, channels, raw_config)
        raw_score = minmax(np.asarray(raw_score_values))
    else:
        raw_score = np.zeros(len(test))

    if score_config.get("kshape", False):
        kshape_score, _, kshape_timings = score_kshape_channels(
            train,
            test,
            selected,
            channels,
            window_size=int(config.get("window_size", 50)),
            max_reference_windows=int(config.get("kshape", {}).get("reference_windows", 500)),
            n_clusters=int(config.get("kshape", {}).get("clusters", 6)),
            distance_batch_size=int(config.get("kshape", {}).get("distance_batch_size", 4096)),
        )
        timings["kshape"] = kshape_timings
    else:
        kshape_score = np.zeros(len(test))

    if score_config.get("dl", False) and not HAS_DL:
        raise SystemExit("Config enables scores.dl, but PyTorch is not installed. Install torch or set scores.dl=false.")

    if score_config.get("dl", False):
        dl_config = config.get("dl", {})
        forecaster = DLForecaster(
            input_dim=len(selected),
            window_size=int(dl_config.get("window_size", 32)),
            hidden_dim=int(dl_config.get("hidden_dim", 64)),
            epochs=int(dl_config.get("epochs", 10)),
            lr=float(dl_config.get("lr", 0.001)),
        )
        dl_start = time.time()
        forecaster.fit(train_selected)
        dl_score = minmax(forecaster.get_scores(test_selected))
        timings["dl"] = {"total": round(time.time() - dl_start, 3)}
    else:
        dl_score = np.zeros(len(test))

    base_scores = {
        "spartan": spartan_score,
        "mp": mp_score,
        "iforest": iforest_score,
        "raw": raw_score,
        "kshape": kshape_score,
        "dl": dl_score,
    }
    include_dl_features = bool(score_config.get("dl", False))

    candidate_config = config.get("candidate_generation", {})
    model_config = config.get("event_model", {})
    thresholds = [float(value) for value in model_config.get("thresholds", [0.35])]
    split_fractions = [float(value) for value in model_config.get("time_splits", [0.65])]
    stacking_config = config.get("score_stacking", {})
    specialists_config = config.get("specialists", {})
    if stacking_config.get("enabled", False):
        split_results = [
            _evaluate_stacked_split(
                base_scores,
                labels,
                channels,
                channel_scores,
                split,
                thresholds,
                model_config,
                candidate_config,
                stacking_config,
                specialists_config,
                include_dl=include_dl_features,
            )
            for split in split_fractions
        ]
        candidate_events = []
        y = np.asarray([], dtype=int)
    else:
        scores = dict(base_scores)
        scores["stacked"] = np.zeros(len(test))
        candidate_events = _build_candidate_events(scores, candidate_config)
        X, y, enriched_events = _event_features(
            candidate_events,
            labels,
            channels,
            channel_scores,
            scores,
            include_stacked=False,
            include_specialists=bool(specialists_config.get("enabled", False)),
            include_dl=include_dl_features,
        )
        split_results = [_evaluate_split(X, y, enriched_events, labels, split, thresholds, model_config) for split in split_fractions]
    valid_results = [result for result in split_results if result["valid"]]
    if not valid_results:
        raise SystemExit("No valid time splits had both positive and negative training events.")

    best = max(valid_results, key=lambda item: item["best_metrics"]["f1"])
    output_scores = best.get("_scores", scores if "scores" in locals() else base_scores)
    best_candidate_events = int(best.get("candidate_events", len(candidate_events)))
    best_positive_candidate_events = int(best.get("positive_candidate_events", int(y.sum()) if len(y) else 0))
    metrics_by_split = [item["best_metrics"] for item in valid_results]
    summary_metrics = {
        "valid_splits": len(valid_results),
        "mean_precision": round(float(np.mean([m["precision"] for m in metrics_by_split])), 4),
        "mean_recall": round(float(np.mean([m["recall"] for m in metrics_by_split])), 4),
        "mean_f1": round(float(np.mean([m["f1"] for m in metrics_by_split])), 4),
        "best_split": best["split_fraction"],
        "best_f1": best["best_metrics"]["f1"],
        "best_candidate_events": best_candidate_events,
        "best_positive_candidate_events": best_positive_candidate_events,
    }

    output_dir = args.output_dir or (ARTIFACTS / "system" / dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction_csv(output_dir / "detected_anomalies.csv", best["best_events"])
    write_json(output_dir / "metrics.json", best["best_metrics"])
    alert_evidence = build_alert_evidence(best["best_events"], output_scores, channels, channel_scores)
    write_alert_evidence(output_dir / "alert_evidence.json", alert_evidence)
    write_mission_alert_report(output_dir / "mission_alerts.md", alert_evidence)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "config_path": str(args.config),
                "config": config,
                "dataset": dataset,
                "channels": channels,
                "candidate_events": best_candidate_events,
                "positive_candidate_events": best_positive_candidate_events,
                "feature_names": _feature_names(
                    bool(stacking_config.get("enabled", False)),
                    bool(specialists_config.get("enabled", False)),
                    include_dl_features,
                ),
                "summary_metrics": summary_metrics,
                "split_results": [
                    {key: value for key, value in result.items() if key not in {"best_events", "_scores"}}
                    for result in split_results
                ],
                "timings_seconds": timings,
                "total_seconds": round(time.time() - started, 3),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Dataset: {dataset}")
    print(f"Config: {args.config}")
    print(f"Output: {output_dir}")
    print(f"Candidate events: {best_candidate_events}")
    print(f"Positive candidate events: {best_positive_candidate_events}")
    print(f"Valid splits: {len(valid_results)}")
    print(f"Mean F1={summary_metrics['mean_f1']:.3f}, mean precision={summary_metrics['mean_precision']:.3f}, mean recall={summary_metrics['mean_recall']:.3f}")
    print(f"Best split={best['split_fraction']}, best F1={best['best_metrics']['f1']:.3f}")


if __name__ == "__main__":
    main()
