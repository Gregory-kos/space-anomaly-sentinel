# Specialist Heads Results

## Purpose

Specialist heads add domain-shaped event features on top of the generic detector scores.

They are not separate detectors. They read each candidate event and produce small expert scores that describe the event from different operational viewpoints.

Implemented specialists:

- `spike_specialist`: short, sharp excursions,
- `drift_specialist`: sustained trend or pre/post shift,
- `shape_specialist`: subsequence or symbolic novelty,
- `multivariate_specialist`: multichannel outlier behavior,
- `consensus_specialist`: detector agreement,
- `channel_support_specialist`: how many telemetry channels support the event,
- `persistence_specialist`: sustained moderate anomaly evidence.

## Command

```bash
python run_system.py --config configs/system_msl_specialists.json --output-dir artifacts/system/MSL_specialists
```

## Result

MSL full-stream result:

```text
candidate events: 83
positive candidate events: 17
valid splits: 5
mean precision: 0.652
mean recall: 0.428
mean F1: 0.515
best F1: 0.526
```

Current best default remains:

```bash
python run_system.py --config configs/system_msl_best.json
```

with:

```text
mean precision: 0.700
mean recall: 0.428
mean F1: 0.527
best F1: 0.556
```

## Interpretation

Specialist heads are now supported, but they are not the default yet because they do not improve MSL full-stream F1.

This is still useful for the research story:

> Mission-specific specialists can be added as structured event evidence, but they need validation against the event-level triage baseline before becoming operational defaults.

The current system therefore keeps specialists as an experimental architecture branch.
