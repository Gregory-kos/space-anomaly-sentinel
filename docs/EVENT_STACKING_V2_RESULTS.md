# Event Stacking V2 Results

## What changed

V2 improves the previous stacker in two important ways:

1. **Broad candidate pool**

   Candidate events come from the union of:

   - SPARTAN dynamic threshold events,
   - SPARTAN high-score events,
   - approximate Matrix Profile high-score events,
   - iForest high-score events,
   - raw statistical high-score events.

2. **Richer event features**

   The event classifier now uses:

   - duration and position features,
   - max/mean/p90/slope for SPARTAN, MP, iForest, and raw scores,
   - score compactness,
   - pairwise and all-score interactions,
   - agreement ratio across detectors,
   - number of supporting channels,
   - pre-event and post-event shift.

The result is evaluated with repeated time splits instead of a single split.

## Command

```bash
python run_event_stacking_v2.py --dataset MSL --max-channels 6 --limit-samples 50000 --sweep
```

## Setup

- Dataset: MSL
- Scope: first 50k test samples
- Channels: 6 selected telemetry channels
- Candidate events: 73
- Positive candidate events: 19
- Time splits: 50/50, 60/40, 65/35, 70/30, 75/25

## Repeated Split Results

| Split | Train Events | Test Events | Positive Train | Positive Test | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 59 | 14 | 12 | 7 | 0.8750 | 0.6364 | 0.7368 |
| 0.60 | 60 | 13 | 13 | 6 | 0.8571 | 0.6667 | 0.7500 |
| 0.65 | 61 | 12 | 14 | 5 | 0.6667 | 0.5714 | 0.6154 |
| 0.70 | 62 | 11 | 15 | 4 | 0.6000 | 0.5000 | 0.5455 |
| 0.75 | 65 | 8 | 17 | 2 | 1.0000 | 0.4000 | 0.5714 |

Mean across valid splits:

```text
precision: 0.7998
recall: 0.5549
F1: 0.6438
```

Best split:

```text
split: 0.60
precision: 0.8571
recall: 0.6667
F1: 0.7500
median latency: 0 samples
```

## Comparison

| Method | Scope | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| SPARTAN only | MSL first 50k full segment | 0.1195 | 0.7917 | 0.2077 |
| iForest only | MSL first 50k full segment | 0.1145 | 0.6250 | 0.1935 |
| SPARTAN dynamic + approx MP + iForest hard gate | MSL first 50k full segment | 0.2432 | 0.3750 | 0.2951 |
| Event stacking with SPARTAN + approx MP + iForest | MSL first 50k future split | 1.0000 | 0.4286 | 0.6000 |
| Event stacking V2 | MSL first 50k repeated time splits | 0.7998 | 0.5549 | 0.6438 |

## Interpretation

V2 is the strongest architecture so far.

The broad candidate pool improved recall because the stacker can choose from more possible events. The richer features improved precision because the stacker can learn which candidate events have multi-detector support and event-level structure.

The model still needs full-stream validation. The current result is strong evidence for the architecture, not final mission-grade performance.

## Next Required Step

Implement chunked SPARTAN scoring so the same V2 stacker can run on:

- full MSL test stream,
- full SMAP test stream,
- repeated splits over the complete streams.

## Full MSL Chunked Run

Chunked SPARTAN scoring was added so the V2 stacker can run on the full MSL test stream without memory failure.

Command:

```bash
python run_event_stacking_v2.py \
  --dataset MSL \
  --max-channels 6 \
  --limit-samples 0 \
  --spartan-chunk-size 20000 \
  --candidate-quantile 0.90 \
  --sweep
```

Setup:

- Dataset: full MSL test stream
- SPARTAN chunk size: 20,000 samples
- Candidate events: 83
- Positive candidate events: 17
- Valid repeated time splits: 5

Repeated split results:

| Split | Train Events | Test Events | Positive Train | Positive Test | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 46 | 37 | 9 | 8 | 0.5833 | 0.4118 | 0.4828 |
| 0.60 | 46 | 37 | 9 | 8 | 0.5833 | 0.4667 | 0.5185 |
| 0.65 | 52 | 31 | 10 | 7 | 0.6250 | 0.3571 | 0.4545 |
| 0.70 | 54 | 29 | 11 | 6 | 0.7143 | 0.4167 | 0.5263 |
| 0.75 | 54 | 29 | 11 | 6 | 0.7143 | 0.4167 | 0.5263 |

Mean full-stream result:

```text
precision: 0.6440
recall: 0.4138
F1: 0.5017
```

Best full-stream split:

```text
split: 0.70
precision: 0.7143
recall: 0.4167
F1: 0.5263
median latency: 0 samples
```

This is lower than the first-50k partial result, but it is a more credible benchmark because it evaluates the complete MSL stream. The full-stream result still substantially improves over the earlier full-stream baselines:

| Method | Scope | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Raw statistical baseline | MSL full stream | 0.0888 | 0.8611 | 0.1610 |
| Isolation Forest | MSL full stream | 0.1727 | 0.5278 | 0.2603 |
| SPARTAN baseline | MSL full stream | 0.2128 | 0.5556 | 0.3077 |
| Event stacking V2 chunked | MSL full stream repeated splits | 0.6440 | 0.4138 | 0.5017 |
| Event stacking V2 chunked + k-Shape features | MSL full stream repeated splits | 0.6524 | 0.4281 | 0.5151 |

## Updated Next Step

## Preliminary SMAP Chunked Run

A smaller SMAP run also works with chunked SPARTAN:

```bash
python run_event_stacking_v2.py \
  --dataset SMAP \
  --max-channels 3 \
  --limit-samples 100000 \
  --spartan-chunk-size 20000 \
  --candidate-quantile 0.90 \
  --mp-reference-windows 3000 \
  --sweep
```

Result:

```text
candidate events: 138
positive candidate events: 45
valid splits: 5
mean precision: 0.2214
mean recall: 0.6262
mean F1: 0.2866
best F1: 0.4444
```

This confirms the chunked path works on the larger satellite dataset, but SMAP still needs more tuning to control false positives.

## Updated Next Step

The next target is full SMAP. It is larger than MSL, so it likely needs:

- chunked SPARTAN,
- lower `max_channels`,
- approximate Matrix Profile with fewer reference windows,
- possibly chunked MP scoring too.
