# Isolation Forest Results

## What was tested

Isolation Forest was tested as a multivariate anomaly detection baseline.

Features:

- selected telemetry channels,
- first difference per channel,
- absolute first difference per channel.

The model is trained on the normal training split and scores the test stream. Thresholds are selected by quantile sweep and high-score regions are grouped into mission events.

## Commands

MSL full test stream:

```bash
python run_iforest_benchmark.py --dataset MSL --max-channels 30 --sweep
```

SMAP partial test stream:

```bash
python run_iforest_benchmark.py --dataset SMAP --max-channels 20 --train-samples 100000 --limit-samples 100000 --sweep
```

## Results

| Dataset | Scope | Precision | Recall | F1 | Median Latency |
| --- | --- | ---: | ---: | ---: | ---: |
| MSL | full, 30 channels | 0.1727 | 0.5278 | 0.2603 | 0 |
| SMAP | first 100k samples, 20 channels | 0.0308 | 0.3077 | 0.0559 | 60 |

## Comparison

| Method | Dataset | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Raw statistical baseline | MSL | 0.0888 | 0.8611 | 0.1610 |
| SPARTAN baseline | MSL | 0.2128 | 0.5556 | 0.3077 |
| Weighted ensemble | MSL | 0.1613 | 0.5556 | 0.2500 |
| Isolation Forest | MSL | 0.1727 | 0.5278 | 0.2603 |

## Conclusion

Isolation Forest is a useful baseline, but it does not beat SPARTAN on MSL in the current setup.

It improves over the raw statistical baseline in F1, but it loses recall and still produces many false positives. On partial SMAP it is weak.

The main value of Isolation Forest in this project is as a classical multivariate ML baseline:

- fast enough for MSL,
- no deep learning dependency,
- uses cross-channel feature space,
- helpful comparison point for SPARTAN and future forecasting models.

The next high-value direction remains forecasting or reconstruction-based anomaly detection with dynamic thresholding.
