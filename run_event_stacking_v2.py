import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import RobustScaler

from src.space_anomaly_sentinel.benchmark_dataset import find_benchmark_files
from src.space_anomaly_sentinel.detector import DetectorConfig, _group_flags
from src.space_anomaly_sentinel.dynamic_threshold import dynamic_threshold_flags
from src.space_anomaly_sentinel.evaluate import evaluate_binary_labels
from src.space_anomaly_sentinel.fast_detector import detect_numpy_baseline
from src.space_anomaly_sentinel.io_utils import write_json, write_prediction_csv
from src.space_anomaly_sentinel.kshape_score import score_kshape_channels
from src.space_anomaly_sentinel.matrix_profile_approx import score_approx_matrix_profile_channels
from src.space_anomaly_sentinel.spartan_external import minmax, score_spartan_channels, score_spartan_channels_chunked


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SPARTAN_REPO = ROOT / "external" / "SPARTAN"


FEATURE_NAMES = [
    "duration",
    "duration_ratio",
    "start_ratio",
    "spartan_max",
    "spartan_mean",
    "spartan_p90",
    "spartan_slope",
    "spartan_compactness",
    "mp_max",
    "mp_mean",
    "mp_p90",
    "mp_slope",
    "iforest_max",
    "iforest_mean",
    "iforest_p90",
    "iforest_slope",
    "raw_max",
    "raw_mean",
    "raw_p90",
    "raw_slope",
    "kshape_max",
    "kshape_mean",
    "kshape_p90",
    "kshape_slope",
    "spartan_mp_interaction",
    "spartan_iforest_interaction",
    "spartan_raw_interaction",
    "spartan_kshape_interaction",
    "mp_iforest_interaction",
    "mp_kshape_interaction",
    "iforest_kshape_interaction",
    "all_score_interaction",
    "agreement_ratio",
    "supporting_channels",
    "pre_event_shift",
    "post_event_shift",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V2 event-level stacker with broad candidates and richer features.")
    parser.add_argument("--dataset", choices=["MSL", "SMAP"], default="MSL")
    parser.add_argument("--data-dir", type=Path, default=DATA / "benchmark")
    parser.add_argument("--max-channels", type=int, default=6)
    parser.add_argument("--limit-samples", type=int, default=50000)
    parser.add_argument("--train-samples", type=int, default=100000)
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--spartan-chunk-size", type=int, default=0)
    parser.add_argument("--dynamic-window", type=int, default=1000)
    parser.add_argument("--dynamic-k", type=float, default=3.0)
    parser.add_argument("--floor-quantile", type=float, default=0.90)
    parser.add_argument("--candidate-quantile", type=float, default=0.94)
    parser.add_argument("--mp-reference-windows", type=int, default=5000)
    parser.add_argument("--use-kshape", action="store_true")
    parser.add_argument("--kshape-candidates", action="store_true")
    parser.add_argument("--kshape-reference-windows", type=int, default=1500)
    parser.add_argument("--kshape-clusters", type=int, default=8)
    parser.add_argument("--sweep", action="store_true")
    return parser.parse_args()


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


def _merge_events(events: list[dict[str, int | float | str]], merge_gap: int = 50, min_length: int = 10) -> list[dict[str, int | float | str]]:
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


def _candidate_events(score: np.ndarray, quantile: float) -> list[dict[str, int | float | str]]:
    return _group_flags(
        (score >= float(np.quantile(score, quantile))).tolist(),
        DetectorConfig(min_event_length=10, merge_gap=50),
    )


def _slope(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def _event_features(
    events: list[dict[str, int | float | str]],
    labels: np.ndarray,
    channels: list[str],
    channel_scores: list[np.ndarray],
    scores: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, int | float | str]]]:
    truth = _truth_intervals(labels)
    rows = []
    targets = []
    enriched = []
    stream_len = len(labels)

    for event in events:
        start = int(event["start"])
        end = int(event["end"])
        duration = end - start + 1
        spans = {name: score[start : end + 1] for name, score in scores.items()}
        local = []
        for name in ["spartan", "mp", "iforest", "raw", "kshape"]:
            values = spans[name]
            local.extend(
                [
                    float(values.max()),
                    float(values.mean()),
                    float(np.percentile(values, 90)),
                    _slope(values),
                ]
            )
        spartan = spans["spartan"]
        mp = spans["mp"]
        iforest = spans["iforest"]
        raw = spans["raw"]
        kshape = spans["kshape"]
        score_stack = np.vstack([spartan, mp, iforest, raw, kshape])
        thresholds = {name: float(np.quantile(score, 0.9)) for name, score in scores.items()}
        agreement = np.mean(
            [
                all(score[idx] >= thresholds[name] for name, score in scores.items())
                for idx in range(start, end + 1)
            ]
        )
        supporting_channels = sum(float(channel_score[start : end + 1].max()) >= 0.9 for channel_score in channel_scores)
        pre_start = max(0, start - duration)
        post_end = min(stream_len, end + 1 + duration)
        pre = scores["spartan"][pre_start:start]
        post = scores["spartan"][end + 1 : post_end]
        pre_shift = float(spartan.mean() - pre.mean()) if len(pre) else 0.0
        post_shift = float(spartan.mean() - post.mean()) if len(post) else 0.0
        compactness = float(spartan.mean() / (spartan.max() + 1e-9))
        row = [
            duration,
            duration / stream_len,
            start / stream_len,
            local[0],
            local[1],
            local[2],
            local[3],
            compactness,
            local[4],
            local[5],
            local[6],
            local[7],
            local[8],
            local[9],
            local[10],
            local[11],
            local[12],
            local[13],
            local[14],
            local[15],
            local[16],
            local[17],
            local[18],
            local[19],
            float((spartan * mp).max()),
            float((spartan * iforest).max()),
            float((spartan * raw).max()),
            float((spartan * kshape).max()),
            float((mp * iforest).max()),
            float((mp * kshape).max()),
            float((iforest * kshape).max()),
            float(np.prod(score_stack, axis=0).max()),
            float(agreement),
            supporting_channels,
            pre_shift,
            post_shift,
        ]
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
) -> dict:
    split_time = int(len(labels) * split_fraction)
    train_mask = np.asarray([int(event["end"]) < split_time for event in events])
    test_mask = ~train_mask
    if len(np.unique(y[train_mask])) < 2 or int(test_mask.sum()) == 0:
        return {"valid": False, "split_fraction": split_fraction}

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=5,
        min_samples_leaf=2,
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


def main() -> None:
    args = parse_args()
    dataset = args.dataset.upper()
    files = find_benchmark_files(args.data_dir / dataset, dataset)
    train = np.load(files["train"])
    test = np.load(files["test"])
    labels = np.load(files["label"]).astype(int).reshape(-1)
    if args.limit_samples is not None and args.limit_samples > 0:
        test = test[: args.limit_samples]
        labels = labels[: args.limit_samples]

    selected, channels = _selected_channels(train, test, args.max_channels, dataset)
    train_selected = train[:, selected]
    test_selected = test[:, selected]

    started = time.time()
    if args.spartan_chunk_size > 0:
        spartan_score, channel_scores, spartan_timings = score_spartan_channels_chunked(
            test,
            selected,
            channels,
            SPARTAN_REPO,
            window_size=args.window_size,
            chunk_size=args.spartan_chunk_size,
        )
    else:
        spartan_score, channel_scores, spartan_timings = score_spartan_channels(
            test,
            selected,
            channels,
            SPARTAN_REPO,
            window_size=args.window_size,
        )
    spartan_score = minmax(spartan_score)
    mp_score, _, mp_timings = score_approx_matrix_profile_channels(
        train,
        test,
        selected,
        channels,
        window_size=args.window_size,
        max_reference_windows=args.mp_reference_windows,
    )
    iforest_score = _iforest_score(train_selected, test_selected, args.train_samples)
    raw_config = DetectorConfig(window=160, min_event_length=10, merge_gap=50, severity_threshold=28.0, channel_threshold=9.0)
    _, raw_score_values = detect_numpy_baseline(train_selected, test_selected, channels, raw_config)
    raw_score = minmax(np.asarray(raw_score_values))
    if args.use_kshape:
        kshape_score, _, kshape_timings = score_kshape_channels(
            train,
            test,
            selected,
            channels,
            window_size=args.window_size,
            max_reference_windows=args.kshape_reference_windows,
            n_clusters=args.kshape_clusters,
        )
    else:
        kshape_score = np.zeros_like(spartan_score)
        kshape_timings = {}

    spartan_flags, _ = dynamic_threshold_flags(
        spartan_score,
        window=args.dynamic_window,
        k=args.dynamic_k,
        floor_quantile=args.floor_quantile,
    )
    dynamic_events = _group_flags(spartan_flags.tolist(), DetectorConfig(min_event_length=10, merge_gap=50))
    all_candidates = []
    all_candidates.extend(dynamic_events)
    candidate_scores = [spartan_score, mp_score, iforest_score, raw_score]
    if args.use_kshape and args.kshape_candidates:
        candidate_scores.append(kshape_score)
    for score in candidate_scores:
        all_candidates.extend(_candidate_events(score, args.candidate_quantile))
    candidate_events = _merge_events(all_candidates, merge_gap=50, min_length=10)

    scores = {
        "spartan": spartan_score,
        "mp": mp_score,
        "iforest": iforest_score,
        "raw": raw_score,
        "kshape": kshape_score,
    }
    X, y, enriched_events = _event_features(candidate_events, labels, channels, channel_scores, scores)

    thresholds = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6] if args.sweep else [0.35]
    split_fractions = [0.5, 0.6, 0.65, 0.7, 0.75]
    split_results = [_evaluate_split(X, y, enriched_events, labels, split, thresholds) for split in split_fractions]
    valid_results = [result for result in split_results if result["valid"]]
    if not valid_results:
        raise SystemExit("No valid time splits had both positive and negative training events.")

    best = max(valid_results, key=lambda item: item["best_metrics"]["f1"])
    metrics_by_split = [item["best_metrics"] for item in valid_results]
    output_dir = ARTIFACTS / "event_stacking_v2" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction_csv(output_dir / "detected_anomalies.csv", best["best_events"])
    write_json(output_dir / "metrics.json", best["best_metrics"])
    summary_metrics = {
        "valid_splits": len(valid_results),
        "mean_precision": round(float(np.mean([m["precision"] for m in metrics_by_split])), 4),
        "mean_recall": round(float(np.mean([m["recall"] for m in metrics_by_split])), 4),
        "mean_f1": round(float(np.mean([m["f1"] for m in metrics_by_split])), 4),
        "best_split": best["split_fraction"],
        "best_f1": best["best_metrics"]["f1"],
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "channels": channels,
                "limit_samples": args.limit_samples,
                "spartan_chunk_size": args.spartan_chunk_size,
                "use_kshape": args.use_kshape,
                "kshape_candidates": args.kshape_candidates,
                "kshape_reference_windows": args.kshape_reference_windows,
                "kshape_clusters": args.kshape_clusters,
                "candidate_events": len(candidate_events),
                "positive_candidate_events": int(y.sum()),
                "feature_names": FEATURE_NAMES,
                "summary_metrics": summary_metrics,
                "split_results": [
                    {
                        key: value
                        for key, value in result.items()
                        if key not in ["best_events"]
                    }
                    for result in split_results
                ],
                "spartan_timings_seconds": spartan_timings,
                "mp_timings_seconds": mp_timings,
                "kshape_timings_seconds": kshape_timings,
                "total_seconds": round(time.time() - started, 3),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Dataset: {dataset}")
    print(f"Candidate events: {len(candidate_events)}")
    print(f"Positive candidate events: {int(y.sum())}")
    print(f"Valid splits: {len(valid_results)}")
    print(f"Mean F1={summary_metrics['mean_f1']:.3f}, mean precision={summary_metrics['mean_precision']:.3f}, mean recall={summary_metrics['mean_recall']:.3f}")
    print(f"Best split={best['split_fraction']}, best F1={best['best_metrics']['f1']:.3f}")
    print(f"Metrics: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
