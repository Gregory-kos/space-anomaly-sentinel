import csv
import json
import zipfile
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve


BENCHMARK_URLS = {
    "SMAP": "https://drive.usercontent.google.com/download?id=1kxiTMOouw1p-yJMkb_Q_CGMjakVNtg3X&confirm=t",
    "MSL": "https://drive.usercontent.google.com/download?id=14STjpszyi6D0B7BUHZ1L4GLUkhhPXE0G&confirm=t",
}


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install numpy first: pip install numpy") from exc
    return np


def download_benchmark_zip(dataset: str, output_dir: Path) -> Path:
    dataset = dataset.upper()
    if dataset not in BENCHMARK_URLS:
        raise ValueError(f"Unknown dataset {dataset}. Choose one of: {', '.join(BENCHMARK_URLS)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / f"{dataset}.zip"
    needs_download = True
    if zip_path.exists():
        try:
            needs_download = not zipfile.is_zipfile(zip_path)
        except OSError:
            needs_download = True
    if needs_download:
        temp_path = output_dir / f"{dataset}.zip.part"
        if temp_path.exists():
            temp_path.unlink()
        urlretrieve(BENCHMARK_URLS[dataset], temp_path)
        temp_path.replace(zip_path)
    return zip_path


def extract_benchmark_zip(zip_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(output_dir)
    return output_dir


def find_benchmark_files(root: Path, dataset: str) -> dict[str, Path]:
    dataset = dataset.upper()
    candidates = {
        "train": list(root.rglob(f"{dataset}_train.npy")),
        "test": list(root.rglob(f"{dataset}_test.npy")),
        "label": list(root.rglob(f"{dataset}_test_label.npy")),
    }
    missing = [name for name, paths in candidates.items() if not paths]
    if missing:
        raise FileNotFoundError(f"Missing files for {dataset}: {', '.join(missing)} under {root}")
    return {name: paths[0] for name, paths in candidates.items()}


def convert_multivariate_to_csv(
    dataset: str,
    files: dict[str, Path],
    output_path: Path,
    max_channels: int | None = None,
) -> tuple[Path, list[str]]:
    np = _require_numpy()
    test = np.load(files["test"])
    labels = np.load(files["label"]).astype(int)
    if len(test.shape) != 2:
        raise ValueError(f"Expected 2D test array, got shape {test.shape}")
    if len(labels.shape) > 1:
        labels = labels.reshape(-1)

    channel_count = test.shape[1] if max_channels is None else min(max_channels, test.shape[1])
    channels = [f"{dataset.lower()}_tm_{idx:02d}" for idx in range(channel_count)]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["t", *channels, "is_anomaly", "anomaly_type"])
        writer.writeheader()
        for idx in range(test.shape[0]):
            writer.writerow(
                {
                    "t": idx,
                    **{channels[col]: f"{float(test[idx, col]):.8f}" for col in range(channel_count)},
                    "is_anomaly": int(labels[idx]),
                    "anomaly_type": f"{dataset}_expert_label" if int(labels[idx]) else "",
                }
            )
    return output_path, channels


def write_benchmark_manifest(dataset: str, files: dict[str, Path], output_path: Path) -> None:
    np = _require_numpy()
    payload = {
        "dataset": dataset.upper(),
        "files": {name: str(path) for name, path in files.items()},
        "shapes": {
            name: list(np.load(path).shape)
            for name, path in files.items()
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
