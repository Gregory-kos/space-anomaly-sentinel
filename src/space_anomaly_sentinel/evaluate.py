def _truth_intervals(rows: list[dict[str, str]]) -> list[tuple[int, int, str]]:
    intervals: list[tuple[int, int, str]] = []
    start: int | None = None
    label = ""

    for idx, row in enumerate(rows):
        is_anomaly = int(row["is_anomaly"]) == 1
        if is_anomaly and start is None:
            start = idx
            label = row["anomaly_type"]
        elif not is_anomaly and start is not None:
            intervals.append((start, idx - 1, label))
            start = None
            label = ""

    if start is not None:
        intervals.append((start, len(rows) - 1, label))
    return intervals


def _truth_intervals_from_labels(labels: list[int]) -> list[tuple[int, int, str]]:
    intervals: list[tuple[int, int, str]] = []
    start: int | None = None
    for idx, label in enumerate(labels):
        is_anomaly = int(label) == 1
        if is_anomaly and start is None:
            start = idx
        elif not is_anomaly and start is not None:
            intervals.append((start, idx - 1, "expert_label"))
            start = None
    if start is not None:
        intervals.append((start, len(labels) - 1, "expert_label"))
    return intervals


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return max(a_start, b_start) <= min(a_end, b_end)


def evaluate_predictions(
    rows: list[dict[str, str]], predictions: list[dict[str, int | float | str]]
) -> dict[str, float | int | None]:
    truth = _truth_intervals(rows)
    return evaluate_intervals(truth, predictions)


def evaluate_binary_labels(
    labels: list[int], predictions: list[dict[str, int | float | str]]
) -> dict[str, float | int | None]:
    truth = _truth_intervals_from_labels(labels)
    return evaluate_intervals(truth, predictions)


def evaluate_intervals(
    truth: list[tuple[int, int, str]], predictions: list[dict[str, int | float | str]]
) -> dict[str, float | int | None]:
    matched_truth: set[int] = set()
    matched_predictions: set[int] = set()
    latencies: list[int] = []

    for pred_idx, prediction in enumerate(predictions):
        pred_start = int(prediction["start"])
        pred_end = int(prediction["end"])
        for truth_idx, (truth_start, truth_end, _) in enumerate(truth):
            if truth_idx in matched_truth:
                continue
            if _overlaps(pred_start, pred_end, truth_start, truth_end):
                matched_truth.add(truth_idx)
                matched_predictions.add(pred_idx)
                latencies.append(max(0, pred_start - truth_start))
                break

    true_positives = len(matched_predictions)
    false_positives = len(predictions) - true_positives
    false_negatives = len(truth) - len(matched_truth)

    precision = true_positives / (true_positives + false_positives) if predictions else 0.0
    recall = true_positives / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    latencies_sorted = sorted(latencies)
    median_latency = None
    if latencies_sorted:
        midpoint = len(latencies_sorted) // 2
        median_latency = latencies_sorted[midpoint]

    return {
        "truth_events": len(truth),
        "predicted_events": len(predictions),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "median_detection_latency_samples": median_latency,
    }
