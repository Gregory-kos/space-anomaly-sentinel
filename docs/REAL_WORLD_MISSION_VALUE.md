# Real-World Mission Value

## Product framing

Space Anomaly Sentinel should be framed as a **mission health monitoring and anomaly triage system** for spacecraft, satellites, rovers, and long-duration habitat systems.

The real user is not a generic data scientist. The real user is a flight controller, spacecraft systems engineer, rover operations engineer, or autonomy team that needs to answer:

- Is this telemetry behavior expected for the current operating mode?
- Which subsystem is most likely responsible?
- Is the signal drifting slowly toward a fault?
- Did the anomaly start before or after a command/mode change?
- Should this alert be escalated to operations?

## Why this is valuable in space exploration

Space systems produce high-volume telemetry under strict operational constraints. A Mars rover, deep-space spacecraft, or lunar surface habitat cannot rely on constant human intervention because communication can be delayed, bandwidth-limited, or unavailable during critical windows.

Anomaly detection has practical value because it can:

- reduce the time operators spend searching across many telemetry channels,
- detect slow degradation before hard fault limits are crossed,
- support autonomous safing decisions on spacecraft and rovers,
- prioritize alerts by subsystem and severity,
- create interpretable evidence for post-event review.

## Real data path

The project connects to the NASA/JPL SMAP and MSL Curiosity anomaly dataset from the Telemanom work:

- SMAP: Soil Moisture Active Passive satellite telemetry.
- MSL: Mars Science Laboratory / Curiosity rover telemetry.
- Data format: pre-split train/test `.npy` files with labeled anomaly intervals.
- Labels: `labeled_anomalies.csv` with channel id, spacecraft, anomaly sequences, anomaly class, and stream length metadata.

This is a stronger benchmark than purely synthetic data because it contains real spacecraft telemetry, anonymized channel IDs, command-context features, and expert-labeled anomaly intervals.

## What makes this more than a school demo

The project should optimize for mission usefulness, not only model accuracy:

- **Event detection**, not point classification: operators care about incidents with start/end time.
- **Detection latency**: earlier detection is better, especially for autonomous systems.
- **Subsystem attribution**: every alert should name the strongest contributing channel.
- **False alert control**: too many false alarms make operators ignore the system.
- **Explainability**: the system must show why the alert fired.

## MVP acceptance criteria

A meaningful first release should include:

1. Synthetic mission scenario for controlled demos.
2. NASA/JPL SMAP/MSL channel loader.
3. Interpretable robust-statistics detector.
4. Evaluation by precision, recall, F1, event overlap, and latency.
5. Static dashboard showing telemetry traces, anomaly intervals, scores, and primary channel.
6. Clear documentation of operational value and limitations.

## Next research-grade upgrades

- Add LSTM or transformer forecasting baseline.
- Compare statistical detection with learned forecasting error detection.
- Include command/mode context when available.
- Add multi-channel correlation detection for subsystem-level events.
- Add online streaming mode to mimic real operations.
- Add alert severity levels: advisory, warning, critical.
- Add a human-review workflow for accepted/rejected alerts.

## Honest limitations

The current prototype is not flight software. It is a research and operations-support prototype. A deployable mission system would require:

- validation against mission-specific telemetry definitions,
- fault-tree analysis with spacecraft systems engineers,
- rigorous false-positive review,
- integration with command history and operational constraints,
- reliability, audit logging, and security controls.

Those limitations are important. Stating them makes the project more credible, not weaker.
