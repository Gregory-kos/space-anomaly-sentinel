# SMAP/MSL Benchmark Baseline Results

## Dataset

The project was run on the benchmark SMAP and MSL telemetry datasets:

- `<DATASET>_train.npy`: normal training period
- `<DATASET>_test.npy`: test telemetry stream
- `<DATASET>_test_label.npy`: expert anomaly labels

Local shapes:

| Dataset | Train | Test | Label |
| --- | ---: | ---: | ---: |
| SMAP | `135183 x 25` | `427617 x 25` | `427617` |
| MSL | `58317 x 55` | `73729 x 55` | `73729` |

The benchmark path is different from the per-channel Telemanom path. It uses a single multivariate file per mission dataset with one binary label stream.

## Baseline detector

The current fast baseline uses:

- training-set median and robust/standard deviation scaling,
- per-channel deviation scores,
- rate-of-change scores,
- event grouping over consecutive flagged samples.

This is intentionally simple and interpretable. It is not expected to match the NASA/JPL Telemanom LSTM baseline.

## Current benchmark results

Commands:

```bash
python run_benchmark_dataset.py --dataset SMAP
python run_benchmark_dataset.py --dataset MSL
```

Results:

| Dataset | Truth Events | Predicted Events | Precision | Recall | F1 | Median Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SMAP | 67 | 891 | 0.0236 | 0.3134 | 0.0438 | 40 |
| MSL | 36 | 349 | 0.0888 | 0.8611 | 0.1610 | 17 |

## Threshold sweep finding

A small SMAP sweep showed that the simple baseline can be tuned for different operational priorities:

| Mode | Precision | Recall | F1 | Predicted Events | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| High precision | 1.000 | 0.090 | 0.164 | 6 | Few false alerts, misses most events |
| Balanced attempt | 0.078 | 0.403 | 0.130 | 348 | More coverage, too many false alerts |
| Default run | 0.024 | 0.313 | 0.044 | 879 | Too noisy for operations |

## Engineering conclusion

This result is useful because it shows why spacecraft telemetry anomaly detection is a real problem:

- static thresholds miss contextual behavior,
- sparse command/context features can trigger false positives,
- true operational value requires temporal modeling and command-mode awareness,
- event-level false alarm control matters more than point accuracy.

The next serious upgrade should be a forecasting model:

1. Train on `SMAP_train.npy`.
2. Predict the next telemetry vector or reconstruct a window.
3. Score prediction errors on `SMAP_test.npy`.
4. Apply dynamic thresholding and event grouping.
5. Compare against this simple baseline.

This moves the project closer to the NASA/JPL Telemanom approach while keeping our own implementation and dashboard.
