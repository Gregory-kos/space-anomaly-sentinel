import csv
import math
import random
from pathlib import Path


CHANNELS = [
    "battery_voltage",
    "bus_current",
    "thermal_panel_temp",
    "reaction_wheel_rpm",
    "comm_packet_loss",
    "co2_scrubber_delta_p",
]


def _normal_sample(t: int, rng: random.Random) -> dict[str, float]:
    orbit_cycle = math.sin(2 * math.pi * t / 96)
    heater_cycle = 1.0 if (t // 180) % 2 == 0 else -1.0
    command_mode = 1.0 if 620 <= t <= 700 or 1240 <= t <= 1320 else 0.0

    return {
        "battery_voltage": 28.1 + 0.18 * orbit_cycle - 0.12 * command_mode + rng.gauss(0, 0.035),
        "bus_current": 7.0 + 0.35 * command_mode + 0.10 * math.cos(2 * math.pi * t / 144) + rng.gauss(0, 0.045),
        "thermal_panel_temp": 18.5 + 2.4 * orbit_cycle + 0.8 * heater_cycle + rng.gauss(0, 0.18),
        "reaction_wheel_rpm": 2550 + 120 * math.sin(2 * math.pi * t / 220) + 190 * command_mode + rng.gauss(0, 18),
        "comm_packet_loss": max(0.0, 0.018 + 0.012 * abs(orbit_cycle) + rng.gauss(0, 0.006)),
        "co2_scrubber_delta_p": 1.25 + 0.04 * math.sin(2 * math.pi * t / 280) + rng.gauss(0, 0.012),
    }


def _inject_anomalies(t: int, row: dict[str, float]) -> tuple[dict[str, float], str]:
    labels: list[str] = []

    if 330 <= t <= 348:
        row["battery_voltage"] -= 1.25
        row["bus_current"] += 0.9
        labels.append("power_bus_transient")

    if 735 <= t <= 820:
        drift = (t - 735) / 85
        row["thermal_panel_temp"] += 1.2 + 5.0 * drift
        labels.append("thermal_runaway_drift")

    if 1045 <= t <= 1052:
        row["reaction_wheel_rpm"] += 980
        labels.append("reaction_wheel_spike")

    if 1285 <= t <= 1355:
        row["comm_packet_loss"] += 0.18 + 0.05 * math.sin(2 * math.pi * t / 9)
        labels.append("high_gain_antenna_dropout")

    if 1540 <= t <= 1690:
        clog = (t - 1540) / 150
        row["co2_scrubber_delta_p"] += 0.12 + 0.95 * clog
        labels.append("life_support_filter_clog")

    return row, "|".join(labels)


def generate_demo_telemetry(path: Path, samples: int = 1800, seed: int = 7) -> None:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["t", *CHANNELS, "is_anomaly", "anomaly_type"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for t in range(samples):
            values = _normal_sample(t, rng)
            values, anomaly_type = _inject_anomalies(t, values)
            row = {
                "t": t,
                **{name: f"{values[name]:.6f}" for name in CHANNELS},
                "is_anomaly": 1 if anomaly_type else 0,
                "anomaly_type": anomaly_type,
            }
            writer.writerow(row)
