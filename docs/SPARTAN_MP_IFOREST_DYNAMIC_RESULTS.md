# SPARTAN + Approximate Matrix Profile + iForest with Dynamic Threshold

## What was tested

This experiment uses a more operational anomaly pipeline:

```text
SPARTAN score
-> dynamic threshold
-> candidate events
-> approximate Matrix Profile support
-> Isolation Forest support
-> mission alerts
```

The Matrix Profile component is currently an approximate nearest-neighbor profile:

- sliding windows are extracted from each selected telemetry channel,
- train windows act as normal reference subsequences,
- test windows are scored by nearest-neighbor distance to normal windows,
- per-channel scores are combined with max pooling.

This is not an exact all-pairs Matrix Profile implementation. It is a scalable approximation suitable for testing whether MP-style subsequence novelty helps the mission-alert pipeline.

## Command

Full MSL hit memory limits in the current sandbox when SPARTAN built its window/PCA tensor, so this run used the first 50k test samples:

```bash
python run_spartan_mp_iforest_dynamic.py \
  --dataset MSL \
  --max-channels 6 \
  --window-size 50 \
  --limit-samples 50000 \
  --dynamic-k 3.0 \
  --floor-quantile 0.90 \
  --dynamic-window 1000 \
  --sweep
```

## Result

```text
truth events: 24
SPARTAN dynamic candidate events: 48
predicted events: 37
true positives: 9
false positives: 28
false negatives: 15

precision: 0.2432
recall: 0.3750
F1: 0.2951
median latency: 0 samples
```

Best support rule:

```text
support mode: AND
MP quantile: 0.85
iForest quantile: 0.95
```

## Partial MSL comparison

Same 50k-sample scope:

| Method | Precision | Recall | F1 | Predicted Events |
| --- | ---: | ---: | ---: | ---: |
| SPARTAN only | 0.1195 | 0.7917 | 0.2077 | 159 |
| iForest only | 0.1145 | 0.6250 | 0.1935 | 131 |
| SPARTAN dynamic + approx MP + iForest | 0.2432 | 0.3750 | 0.2951 | 37 |

## Interpretation

The combined pipeline reduces false positives sharply and improves F1 on this partial MSL run. It gives up recall, but the alerts that remain are more precise.

This is useful for a mission-operations setting where we may want two alert layers:

- broad monitoring layer: high recall, accepts more false positives,
- high-confidence triage layer: lower recall, fewer false positives.

The SPARTAN + MP + iForest dynamic pipeline is currently closer to the high-confidence triage layer.

## Next improvements

- Add exact Matrix Profile via a properly installed `stumpy` or another MP library.
- Add chunked SPARTAN scoring so full MSL/SMAP can run without memory pressure.
- Sweep dynamic threshold parameters more broadly.
- Feed MP and iForest support into the event-level stacker instead of hard gating.
- Report false alerts per 10k samples in addition to F1.
