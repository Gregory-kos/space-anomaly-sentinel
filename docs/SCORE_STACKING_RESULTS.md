# Score-Level Stacking Results

## Purpose

Score-level stacking tests whether the detector score streams can be fused before event triage.

The stacker uses only existing score outputs:

- SPARTAN symbolic novelty,
- approximate Matrix Profile novelty,
- Isolation Forest score,
- raw robust statistical score,
- optional k-Shape score.

For each repeated time split, the stacker is trained only on timestamp labels before the split and then produces a normalized `stacked` score. This avoids using future labels when evaluating later telemetry.

## Implemented Variants

### Stacked Score as Candidate Generator

Command:

```bash
python run_system.py --config configs/system_msl_score_stacking.json --output-dir artifacts/system/MSL_score_stacking
```

Result:

```text
candidate events: 82
positive candidate events: 17
valid splits: 5
mean precision: 0.644
mean recall: 0.414
mean F1: 0.502
best F1: 0.526
```

### Stacked Score as Triage Feature Only

Command:

```bash
python run_system.py --config configs/system_msl_score_stacking_features_only.json --output-dir artifacts/system/MSL_score_stacking_features_only
```

Result:

```text
candidate events: 83
positive candidate events: 17
valid splits: 5
mean precision: 0.652
mean recall: 0.428
mean F1: 0.515
best F1: 0.526
```

## Current Conclusion

Score-level stacking is now supported, but it is not the best MSL default yet.

The current best full-stream MSL configuration remains:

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

## Paper-Angle Takeaway

This is still valuable: the experiment shows that naive supervised fusion of point-level scores does not automatically beat event-level mission triage.

A defensible claim is:

> In this telemetry setting, event-level triage over candidate intervals is more useful than simply learning a point-level stacked anomaly score from detector outputs.

That makes the project stronger because it includes a negative result and supports the architecture choice.
