# Ensemble Results

## What was tested

The ensemble combines two anomaly scores:

- raw statistical baseline score from training-set deviation and rate-of-change,
- SPARTAN symbolic novelty score from per-channel symbolic windows and KNN distance.

The fused score is:

```text
ensemble_score = (1 - w) * raw_score + w * spartan_score
```

The runner sweeps `w` and threshold quantiles, groups high-score regions into events, and evaluates against NASA/JPL labels.

## Command

```bash
python run_ensemble_benchmark.py --dataset MSL --max-channels 6 --sweep
```

## Best MSL ensemble result

```text
SPARTAN weight: 0.25
threshold quantile: 0.985
precision: 0.1613
recall: 0.5556
F1: 0.2500
median latency: 9 samples
```

## Comparison

| Method | Precision | Recall | F1 | Median Latency |
| --- | ---: | ---: | ---: | ---: |
| Raw statistical baseline | 0.0888 | 0.8611 | 0.1610 | 17 |
| SPARTAN baseline | 0.2128 | 0.5556 | 0.3077 | 0 |
| Weighted ensemble | 0.1613 | 0.5556 | 0.2500 | 9 |

## Conclusion

The first weighted ensemble does not beat SPARTAN-only on MSL. The raw statistical score adds useful recall in isolation, but when linearly fused with SPARTAN it also adds noise and false positives.

This is still a useful result. It tells us the next ensemble should not be a simple weighted average. Better options:

- event-level voting instead of point-score averaging,
- SPARTAN as primary detector and raw score as confidence modifier,
- per-channel learned weights,
- dynamic thresholding per score stream,
- stacking model trained on event features.
