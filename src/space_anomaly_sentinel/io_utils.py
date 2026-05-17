import csv
import json
from pathlib import Path


def read_telemetry(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_prediction_csv(path: Path, predictions: list[dict[str, int | float | str]]) -> None:
    fieldnames = ["start", "end", "duration", "max_score", "primary_channel"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for prediction in predictions:
            writer.writerow({name: prediction.get(name, "") for name in fieldnames})


def write_json(path: Path, payload: dict[str, float | int | None]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
