# Event Stacking with Matrix Profile and iForest Features

## What was tested

This experiment uses the strongest architecture so far:

```text
SPARTAN score
-> dynamic threshold
-> candidate events
-> event features from SPARTAN + approximate Matrix Profile + iForest
-> Random Forest event triage model
-> high-confidence mission alerts
```

Unlike hard gating, the triage model learns how much each signal should matter for an event.

## Command

```bash
python run_event_stacking_mp.py --dataset MSL --max-channels 6 --limit-samples 50000 --sweep
```

## Evaluation setup

This is a partial MSL future-split experiment:

- first 50k test samples only,
- first 65% of that segment for event classifier training,
- final 35% for future-style event evaluation.

This is not directly comparable to full-stream baselines, but it is a useful test of the architecture.

## Result

```text
candidate events: 53
train events: 23
test events: 30
positive train events: 7
positive test candidate events: 4

truth events in future segment: 7
predicted mission alerts: 3
true positives: 3
false positives: 0
false negatives: 4

precision: 1.000
recall: 0.429
F1: 0.600
median latency: 0 samples
```

Best decision threshold:

```text
0.5
```

## Comparison on related partial/future settings

| Method | Scope | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| SPARTAN only | MSL first 50k full segment | 0.1195 | 0.7917 | 0.2077 |
| iForest only | MSL first 50k full segment | 0.1145 | 0.6250 | 0.1935 |
| SPARTAN dynamic + approx MP + iForest hard gate | MSL first 50k full segment | 0.2432 | 0.3750 | 0.2951 |
| Event stacking with SPARTAN + iForest | MSL future split, full stream | 1.0000 | 0.2143 | 0.3529 |
| Event stacking with SPARTAN + approx MP + iForest | MSL first 50k future split | 1.0000 | 0.4286 | 0.6000 |

## Interpretation

Adding approximate Matrix Profile and iForest support as event-level features is better than using them as hard filters.

The model remained conservative, but recall improved compared with the previous event stacker while keeping zero false positives in this split.

This is currently the most promising architecture in the project.

## Caveats

The result is based on a small number of future-split positive events. It should not be presented as final proof. The next required step is repeated time-split validation:

- split A: 50/50,
- split B: 60/40,
- split C: 70/30,
- optionally rolling-origin evaluation.

The full MSL/SMAP pipeline also needs chunked SPARTAN scoring to avoid memory pressure.
