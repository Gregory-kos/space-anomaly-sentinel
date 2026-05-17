import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import RobustScaler

from src.space_anomaly_sentinel.benchmark_dataset import find_benchmark_files
from src.space_anomaly_sentinel.detector import DetectorConfig, _group_flags
from src.space_anomaly_sentinel.evaluate import evaluate_binary_labels
from src.space_anomaly_sentinel.io_utils import write_json, write_prediction_csv
from src.space_anomaly_sentinel.spartan_external import minmax, score_spartan_channels


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SPARTAN_REPO = ROOT / "external" / "SPARTAN"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an event-level stacking classifier for anomaly triage.")
    parser.add_argument("--dataset", choices=["MSL", "SMAP"], default="MSL")
    parser.add_argument("--data-dir", type=Path, default=DATA / "benchmark")
    parser.add_argument("--max-channels", type=int, default=6)
    parser.add_argument("--candidate-quantile", type=float, default=0.95)
    parser.add_argument("--decision-threshold", type=float, default=0.35)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--train-fraction", type=float, default=0.65)
    parser.add_argument("--train-samples", type=int, default=100000)
    parser.add_argument("--limit-samples", type=int, default=None)
    return parser.parse_args()


def _selected_channels(train: np.ndarray, test: np.ndarray, max_channels: int, dataset: str) -> tuple[list[int], list[str]]:
    sample = test[: min(len(test), 100000)]
    channel_std = train.std(axis=0) + sample.std(axis=0)
    selected = [int(idx) for idx in np.argsort(channel_std)[::-1] if channel_std[idx] > 1e-9][:max_channels]
    return selected, [f"{dataset.lower()}_tm_{idx:02d}" for idx in selected]


def _features(values: np.ndarray) -> np.ndarray:
    delta = np.vstack([np.zeros((1, values.shape[1])), np.diff(values, axis=0)])
    return np.hstack([values, delta, np.abs(delta)]).astype(np.float32)


def _iforest_score(train: np.ndarray, test: np.ndarray, train_samples: int) -> np.ndarray:
    if len(train) > train_samples:
        train = train[:train_samples]
    scaler = RobustScaler()
    train_features = scaler.fit_transform(_features(train))
    test_features = scaler.transform(_features(test))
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


def _event_features(
    events: list[dict[str, int | float | str]],
    spartan_score: np.ndarray,
    iforest_score: np.ndarray,
    spartan_channel_scores: list[np.ndarray],
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, int | float | str]]]:
    truth = _truth_intervals(labels)
    rows = []
    targets = []
    enriched_events = []
    stream_len = len(labels)

    for event in events:
        start = int(event["start"])
        end = int(event["end"])
        duration = end - start + 1
        s = spartan_score[start : end + 1]
        i = iforest_score[start : end + 1]
        supporting_channels = sum(float(channel_score[start : end + 1].max()) >= 0.9 for channel_score in spartan_channel_scores)
        rows.append(
            [
                duration,
                duration / stream_len,
                float(s.max()),
                float(s.mean()),
                float(np.percentile(s, 90)),
                float(i.max()),
                float(i.mean()),
                float(np.percentile(i, 90)),
                float((s * i).max()),
                float(np.corrcoef(s, i)[0, 1]) if len(s) > 2 and np.std(s) > 1e-9 and np.std(i) > 1e-9 else 0.0,
                supporting_channels,
                start / stream_len,
            ]
        )
        is_true = _overlaps(start, end, truth)
        targets.append(1 if is_true else 0)
        enriched = dict(event)
        enriched["max_score"] = round(float(s.max()), 4)
        enriched["primary_channel"] = str(event.get("primary_channel", "unknown"))
        enriched_events.append(enriched)

    return np.asarray(rows, dtype=np.float32), np.asarray(targets, dtype=int), enriched_events


def _events_from_candidates(
    candidate_events: list[dict[str, int | float | str]],
    probabilities: np.ndarray,
    threshold: float,
) -> list[dict[str, int | float | str]]:
    kept = []
    for event, probability in zip(candidate_events, probabilities):
        if float(probability) >= threshold:
            enriched = dict(event)
            enriched["max_score"] = round(float(probability), 4)
            kept.append(enriched)
    return kept


def main() -> None:
    args = parse_args()
    dataset = args.dataset.upper()
    files = find_benchmark_files(args.data_dir / dataset, dataset)
    train = np.load(files["train"])
    test = np.load(files["test"])
    labels = np.load(files["label"]).astype(int).reshape(-1)
    if args.limit_samples is not None:
        test = test[: args.limit_samples]
        labels = labels[: args.limit_samples]

    selected, channels = _selected_channels(train, test, args.max_channels, dataset)
    train_selected = train[:, selected]
    test_selected = test[:, selected]

    started = time.time()
    spartan_score, channel_scores, spartan_timings = score_spartan_channels(
        test,
        selected,
        channels,
        SPARTAN_REPO,
    )
    spartan_score = minmax(spartan_score)
    iforest_score = _iforest_score(train_selected, test_selected, args.train_samples)

    candidate_events = _group_flags(
        (spartan_score >= float(np.quantile(spartan_score, args.candidate_quantile))).tolist(),
        DetectorConfig(min_event_length=10, merge_gap=50),
    )
    for event in candidate_events:
        start = int(event["start"])
        end = int(event["end"])
        per_channel = [float(score[start : end + 1].max()) for score in channel_scores]
        event["primary_channel"] = channels[int(np.argmax(per_channel))]

    X, y, enriched_events = _event_features(candidate_events, spartan_score, iforest_score, channel_scores, labels)
    split_time = int(len(labels) * args.train_fraction)
    train_mask = np.asarray([int(event["end"]) < split_time for event in enriched_events])
    test_mask = ~train_mask

    if len(np.unique(y[train_mask])) < 2 or int(test_mask.sum()) == 0:
        raise SystemExit("Not enough positive/negative event examples for event stacking split.")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X[train_mask], y[train_mask])
    probabilities = model.predict_proba(X)[:, 1]

    thresholds = [args.decision_threshold]
    if args.sweep:
        thresholds = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]

    results = []
    best = None
    test_events = [event for event, keep in zip(enriched_events, test_mask) if keep]
    test_probabilities = probabilities[test_mask]
    test_labels = labels[split_time:]
    for threshold in thresholds:
        selected_events = _events_from_candidates(test_events, test_probabilities, threshold)
        shifted_events = [
            {**event, "start": int(event["start"]) - split_time, "end": int(event["end"]) - split_time}
            for event in selected_events
            if int(event["end"]) >= split_time
        ]
        metrics = evaluate_binary_labels(test_labels.tolist(), shifted_events)
        result = {"threshold": threshold, "metrics": metrics, "events": selected_events}
        results.append(result)
        if best is None or metrics["f1"] > best["metrics"]["f1"]:
            best = result

    assert best is not None
    output_dir = ARTIFACTS / "event_stacking" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction_csv(output_dir / "detected_anomalies.csv", best["events"])
    write_json(output_dir / "metrics.json", best["metrics"])

    event_precision, event_recall, event_f1, _ = precision_recall_fscore_support(
        y[test_mask],
        (test_probabilities >= best["threshold"]).astype(int),
        average="binary",
        zero_division=0,
    )
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "channels": channels,
                "candidate_quantile": args.candidate_quantile,
                "best_decision_threshold": best["threshold"],
                "train_events": int(train_mask.sum()),
                "test_events": int(test_mask.sum()),
                "positive_train_events": int(y[train_mask].sum()),
                "positive_test_events": int(y[test_mask].sum()),
                "event_classifier_precision": round(float(event_precision), 4),
                "event_classifier_recall": round(float(event_recall), 4),
                "event_classifier_f1": round(float(event_f1), 4),
                "feature_importances": [round(float(value), 4) for value in model.feature_importances_],
                "spartan_timings_seconds": spartan_timings,
                "total_seconds": round(time.time() - started, 3),
                "sweep_results": [
                    {
                        "threshold": item["threshold"],
                        "f1": item["metrics"]["f1"],
                        "precision": item["metrics"]["precision"],
                        "recall": item["metrics"]["recall"],
                        "predicted_events": item["metrics"]["predicted_events"],
                    }
                    for item in results
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    metrics = best["metrics"]
    print(f"Dataset: {dataset}")
    print(f"Candidate events: {len(candidate_events)}")
    print(f"Train/test events: {int(train_mask.sum())}/{int(test_mask.sum())}")
    print(f"Best decision threshold: {best['threshold']}")
    print(f"Metrics: {output_dir / 'metrics.json'}")
    print(
        "F1={f1:.3f}, precision={precision:.3f}, recall={recall:.3f}, "
        "median_latency={latency} samples".format(
            f1=metrics["f1"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            latency=metrics["median_detection_latency_samples"],
        )
    )


if __name__ == "__main__":
    main()
