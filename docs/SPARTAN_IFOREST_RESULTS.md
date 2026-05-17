# SPARTAN + Isolation Forest Results

## Why combine them

SPARTAN and Isolation Forest look at different parts of the anomaly detection problem:

- **SPARTAN** detects unusual symbolic time-series patterns in each telemetry channel.
- **Isolation Forest** detects multivariate outliers across telemetry values and rate-of-change features.

This makes the combination conceptually useful. It tests whether symbolic temporal novelty and multivariate feature-space novelty reinforce each other.

## Weighted fusion

Command:

```bash
python run_spartan_iforest_ensemble.py --dataset MSL --max-channels 6 --sweep
```

Best result:

```text
SPARTAN weight: 1.0
threshold quantile: 0.975
precision: 0.1979
recall: 0.5278
F1: 0.2879
median latency: 0 samples
```

The sweep selected SPARTAN-only, which means the Isolation Forest score hurt simple linear fusion.

## Gate-style ensemble

Command:

```bash
python run_spartan_iforest_gate.py --dataset MSL --max-channels 6 --sweep
```

Best result:

```text
SPARTAN quantile: 0.975
iForest support quantile: 0.95
precision: 0.2111
recall: 0.5278
F1: 0.3016
median latency: 0 samples
```

## Comparison

| Method | Precision | Recall | F1 | Predicted Events |
| --- | ---: | ---: | ---: | ---: |
| Raw statistical baseline | 0.0888 | 0.8611 | 0.1610 | 349 |
| Isolation Forest | 0.1727 | 0.5278 | 0.2603 | 110 |
| SPARTAN baseline | 0.2128 | 0.5556 | 0.3077 | 94 |
| SPARTAN + iForest weighted | 0.1979 | 0.5278 | 0.2879 | 96 |
| SPARTAN + iForest gate | 0.2111 | 0.5278 | 0.3016 | 90 |

## Conclusion

The SPARTAN + iForest gate is close to SPARTAN-only and slightly reduces predicted events, but it does not beat SPARTAN-only F1 in the current setup.

This is still useful:

- it confirms SPARTAN is currently the strongest component,
- it shows iForest can act as a false-positive filter,
- it gives us a more operational architecture: candidate generation plus independent support check.

The next better version should be event-level stacking:

- features from SPARTAN event score,
- features from iForest support,
- event duration,
- number of supporting channels,
- rate-of-change strength,
- dynamic threshold context.

That is more promising than point-level weighted averaging.
