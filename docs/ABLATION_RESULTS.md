# MSL Ablation Suite

## Purpose

The ablation suite evaluates the unified system as a system, not as isolated scripts.

Command:

```bash
python run_suite.py --suite configs/suites/msl_ablation_suite.json
```

Outputs:

- `artifacts/suites/msl_ablation_suite/results.csv`
- `artifacts/suites/msl_ablation_suite/results.md`
- per-run configs and metrics under `artifacts/suites/msl_ablation_suite/<RUN>/`

## Results

| Run | Candidates | Positive Candidates | Mean Precision | Mean Recall | Mean F1 | Best F1 | Best Precision | Best Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no_kshape | 83 | 17 | 0.7000 | 0.4281 | 0.5268 | 0.5556 | 0.8333 | 0.4167 |
| full_system | 83 | 17 | 0.6524 | 0.4281 | 0.5151 | 0.5263 | 0.7143 | 0.4167 |
| no_dynamic | 83 | 17 | 0.6524 | 0.4281 | 0.5151 | 0.5263 | 0.7143 | 0.4167 |
| no_mp | invalid | invalid | - | - | - | - | - | - |
| no_iforest | invalid | invalid | - | - | - | - | - | - |
| no_raw | invalid | invalid | - | - | - | - | - | - |
| no_spartan | invalid | invalid | - | - | - | - | - | - |
| spartan_only | invalid | invalid | - | - | - | - | - | - |

## Interpretation

The current MSL ablation tells us three useful things:

1. **The strongest current config excludes k-Shape.**

   k-Shape slightly helped in a previous single run, but the suite result shows `no_kshape` is better on the current full-stream repeated-split protocol:

   ```text
   no_kshape mean F1: 0.5268
   full_system mean F1: 0.5151
   ```

   This means k-Shape should remain optional, not default.

2. **Dynamic thresholding is not currently adding value in this full MSL config.**

   `full_system` and `no_dynamic` are identical in this suite. The broad quantile candidate pool is already capturing the same events.

3. **Several ablations are invalid because they fail to produce a trainable event-level setup.**

   “Invalid” does not mean the detector itself has zero anomaly-detection ability. It means the candidate pool after ablation did not provide enough positive and negative event examples across repeated time splits for event-level stacking.

   This is still an important systems result: the event-level triage pipeline depends on a sufficiently diverse candidate pool.

## Paper-Angle Takeaway

The ablation supports a systems claim:

> Event-level anomaly triage is sensitive to candidate pool diversity; removing major evidence streams can make downstream event learning infeasible, not merely less accurate.

This is more operationally relevant than point-score F1 alone.

## Updated Default Recommendation

For MSL full-stream evaluation, use `no_kshape` as the current best default:

```bash
python run_system.py --config configs/ablations/msl_no_kshape.json
```

Current result:

```text
mean precision: 0.7000
mean recall: 0.4281
mean F1: 0.5268
best F1: 0.5556
```

## Next Improvements

- Add candidate-pool diagnostics: candidate recall and candidate false-positive density.
- Tune configs so ablations remain trainable when possible.
- Add a “candidate generation only” benchmark before event stacking.
- Run SMAP ablations after MSL protocol is stable.
