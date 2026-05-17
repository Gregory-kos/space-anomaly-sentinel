# Hierarchical Mission Anomaly Triage Architecture

## Overview

Space Anomaly Sentinel now follows a hierarchical architecture:

```text
Telemetry
-> score engines
-> optional score-level stacking
-> candidate event pool
-> optional specialist heads
-> event evidence objects
-> event triage model
-> mission alert report
```

This is closer to mission operations than a point-level anomaly detector. The goal is not only to mark anomalous samples, but to promote a smaller set of explainable, high-confidence mission alerts.

## Layers

### 1. Score Engines

The system can produce multiple evidence streams:

- SPARTAN symbolic novelty,
- approximate Matrix Profile subsequence novelty,
- Isolation Forest multivariate outlier score,
- raw robust statistical score,
- optional k-Shape distance-to-normal-shape score.

### 2. Score-Level Stacking

An optional supervised score stacker can learn a point-level `stacked` score from the detector outputs on each time split. The stacked score can be used either as another event feature or as an additional candidate generator.

Current MSL testing shows that score-level stacking is useful as an experiment, but it is not the default because it does not beat the event-level triage baseline.

### 3. Candidate Event Pool

Candidate events are generated from:

- dynamic SPARTAN thresholding,
- high-score quantiles from enabled score streams,
- merged event intervals.

This layer prioritizes recall. It should generate enough candidate events for downstream triage.

### 4. Event Feature Extraction

Each event is converted into event-level features:

- duration and position,
- detector max/mean/p90/slope,
- detector agreement,
- score interactions,
- channel support,
- pre-event and post-event shift.

### 5. Specialist Heads

Optional specialist heads add mission-shaped evidence features:

- spike specialist,
- drift specialist,
- shape novelty specialist,
- multivariate specialist,
- detector consensus specialist,
- channel support specialist,
- persistence specialist.

These are experimental. Current MSL results show they do not beat the default triage baseline yet.

### 6. Event Triage Model

A Random Forest triage model is trained on repeated time splits. It decides which candidate events become mission alerts.

This layer prioritizes operational usefulness: fewer false alerts, better alert confidence, and event-level evaluation.

### 7. Evidence and Reports

For each promoted alert, the system writes:

- `alert_evidence.json`: structured machine-readable evidence,
- `mission_alerts.md`: human-readable operator-style report.

Each alert includes:

- severity,
- confidence,
- primary channel,
- supporting detectors,
- channel evidence,
- temporal context,
- operational note.

## Current Best MSL Config

```bash
python run_system.py --config configs/system_msl_best.json
```

Current full-stream MSL result:

```text
mean precision: 0.700
mean recall: 0.428
mean F1: 0.527
best F1: 0.556
```

## Research Claim

The project's strongest claim is:

> Multi-stage, event-level telemetry triage can turn noisy detector scores into fewer, more explainable mission alerts.

This is more defensible than claiming a new state-of-the-art point anomaly detector.
