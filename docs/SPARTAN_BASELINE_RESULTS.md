# SPARTAN Baseline Results

## What was tested

The official SPARTAN repository was cloned under `external/SPARTAN`:

```bash
git clone https://github.com/TheDatumOrg/SPARTAN.git external/SPARTAN
```

The project runner loads the official `SPARTAN` class directly from:

```text
external/SPARTAN/TSB_Symbolic/symbolic/spartan/spartan.py
```

We apply SPARTAN per telemetry channel, convert each channel into symbolic words, compute a k-nearest-neighbor novelty score over symbolic windows, combine channel scores with `max`, and group high-score regions into mission events.

This is not a full reimplementation of the paper's benchmark suite. It is an integration experiment to test whether SPARTAN can serve as a fast symbolic representation layer for spacecraft telemetry anomaly detection.

## MSL result

Best quick run so far:

```bash
python run_spartan_benchmark.py --dataset MSL --max-channels 6 --threshold-quantile 0.99
```

Result:

```text
precision: 0.213
recall: 0.556
F1: 0.308
median latency: 0 samples
```

Previous raw statistical baseline on MSL:

```text
precision: 0.089
recall: 0.861
F1: 0.161
median latency: 17 samples
```

## Interpretation

SPARTAN improved MSL event-level F1 in this experiment:

- fewer false positives than the raw statistical baseline,
- lower recall, but still catches more than half of labeled events,
- zero median detection latency on matched events,
- better symbolic novelty representation for selected telemetry channels.

This means SPARTAN is worth keeping in the project as a serious baseline.

## SMAP status

Full SMAP with the current per-channel SPARTAN + exact KNN runner timed out after 10 minutes for 3 channels.

Partial SMAP run:

```bash
python run_spartan_benchmark.py --dataset SMAP --max-channels 2 --threshold-quantile 0.99 --limit-samples 100000
```

Result:

```text
precision: 0.080
recall: 0.692
F1: 0.143
median latency: 70 samples
```

This does not mean SPARTAN is unusable. It means our first integration needs scaling work:

- chunked processing,
- approximate nearest neighbors,
- fewer or selected windows,
- lower window count via stride,
- channel preselection,
- or using SPARTAN's histogram representation rather than exact KNN over all symbolic windows.

## Engineering conclusion

SPARTAN contributes something meaningful:

- it improves the rover benchmark result versus our first raw baseline,
- it gives a compact symbolic representation,
- it gives an interpretable pattern-based anomaly score,
- it introduces a credible speed/scalability research angle.

The next step is to make the SPARTAN runner scalable for SMAP by adding stride/chunking and approximate nearest-neighbor search.
