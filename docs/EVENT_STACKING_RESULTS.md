# Event-Level Stacking Results

## What was tested

The event-level stacking experiment changes the anomaly detection pipeline:

1. SPARTAN generates candidate anomaly events.
2. Each event is converted into event-level features.
3. A Random Forest classifier learns which candidate events overlap with NASA/JPL anomaly labels.
4. The classifier keeps only high-confidence events.

This is closer to a real operations workflow:

```text
candidate alert -> event features -> triage model -> mission alert
```

## Features

The event classifier uses:

- event duration,
- event position in the stream,
- SPARTAN max/mean/p90 score,
- iForest max/mean/p90 score,
- SPARTAN x iForest interaction,
- SPARTAN/iForest score correlation inside the event,
- number of supporting channels.

## Command

```bash
python run_event_stacking.py --dataset MSL --max-channels 6 --sweep
```

## Evaluation setup

The classifier uses a time-based split:

- first 65% of the stream: event classifier training,
- final 35% of the stream: future-style evaluation.

This is stricter than randomly splitting events because it tests whether the model generalizes forward in time.

## Result on MSL future split

```text
candidate events: 194
train events: 136
test events: 58
positive train events: 34
positive test candidate events: 6

truth events in future segment: 14
predicted mission alerts: 3
true positives: 3
false positives: 0
false negatives: 11

precision: 1.000
recall: 0.214
F1: 0.353
median latency: 9 samples
```

## Interpretation

The event stacker is conservative:

- it keeps very few alerts,
- it removes false positives in this split,
- it misses many true events.

That is not a final detector, but it is operationally meaningful. In mission operations, a high-confidence alert channel can be useful even if it does not catch everything, as long as it is presented as one layer of a broader monitoring system.

## Current comparison

The numbers below are not all identical evaluation setups, so they should be read as directional evidence:

| Method | Dataset/Eval | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Raw statistical baseline | MSL full stream | 0.0888 | 0.8611 | 0.1610 |
| Isolation Forest | MSL full stream | 0.1727 | 0.5278 | 0.2603 |
| SPARTAN baseline | MSL full stream | 0.2128 | 0.5556 | 0.3077 |
| SPARTAN + iForest gate | MSL full stream | 0.2111 | 0.5278 | 0.3016 |
| Event-level stacking | MSL future split | 1.0000 | 0.2143 | 0.3529 |

## Conclusion

Event-level stacking is promising because it changes the problem from noisy point detection to alert triage.

The next improvement should target recall while keeping precision high:

- generate more diverse SPARTAN candidate events,
- add raw statistical score features,
- add event overlap/density features,
- train with cross-validation over several time splits,
- use calibrated probabilities,
- optimize for operations metrics such as false alerts per day and detection latency.
