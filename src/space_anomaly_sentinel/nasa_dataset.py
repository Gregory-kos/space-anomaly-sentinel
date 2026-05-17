import ast
import csv
import json
from pathlib import Path
from typing import Any


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "This command needs numpy to read NASA/JPL .npy files. "
            "Install it with: pip install numpy"
        ) from exc
    return np


def read_labeled_anomalies(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            channel = row.get("chan_id") or row.get("channel_id") or row.get("channel id")
            if not channel:
                continue
            sequences_raw = row.get("anomaly_sequences") or "[]"
            labels[channel] = {
                "spacecraft": row.get("spacecraft", ""),
                "class": row.get("class", ""),
                "anomaly_sequences": ast.literal_eval(sequences_raw),
            }
    return labels


def convert_channel_to_csv(
    data_root: Path,
    labels_path: Path,
    channel_id: str,
    output_path: Path,
) -> Path:
    np = _require_numpy()
    labels = read_labeled_anomalies(labels_path)
    test_path = data_root / "test" / f"{channel_id}.npy"
    if not test_path.exists():
        raise FileNotFoundError(f"Could not find NASA/JPL test channel: {test_path}")

    series = np.load(test_path)
    values = series[:, 0] if len(series.shape) == 2 else series
    channel_labels = labels.get(channel_id, {})
    sequences = channel_labels.get("anomaly_sequences", [])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["t", channel_id, "is_anomaly", "anomaly_type"])
        writer.writeheader()
        for idx, value in enumerate(values):
            anomaly_matches = [
                f"{channel_labels.get('spacecraft', 'NASA')}_{channel_labels.get('class', 'anomaly')}"
                for start, end in sequences
                if int(start) <= idx <= int(end)
            ]
            writer.writerow(
                {
                    "t": idx,
                    channel_id: f"{float(value):.8f}",
                    "is_anomaly": 1 if anomaly_matches else 0,
                    "anomaly_type": "|".join(anomaly_matches),
                }
            )
    return output_path


def write_dataset_manifest(data_root: Path, labels_path: Path, output_path: Path) -> None:
    labels = read_labeled_anomalies(labels_path)
    manifest = []
    for channel_id, meta in sorted(labels.items()):
        test_path = data_root / "test" / f"{channel_id}.npy"
        train_path = data_root / "train" / f"{channel_id}.npy"
        manifest.append(
            {
                "channel_id": channel_id,
                "spacecraft": meta.get("spacecraft", ""),
                "class": meta.get("class", ""),
                "anomaly_sequences": meta.get("anomaly_sequences", []),
                "has_train": train_path.exists(),
                "has_test": test_path.exists(),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
