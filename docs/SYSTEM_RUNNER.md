# Unified System Runner

## Purpose

`run_system.py` is the main entry point for the project. It turns individual experiments into one configurable mission anomaly detection system.

Instead of running separate scripts for SPARTAN, Matrix Profile, iForest, k-Shape, and event stacking, the system runner uses a JSON config to define:

- dataset,
- channel selection,
- score generators,
- candidate generation,
- event features,
- event model,
- repeated time-split evaluation.

## Pipeline

```text
NASA/JPL telemetry
-> score generators
   -> SPARTAN
   -> approximate Matrix Profile
   -> Isolation Forest
   -> raw statistical score
   -> optional k-Shape
-> optional score-level stacking
-> candidate event union
-> event feature extraction
-> optional specialist heads
-> Random Forest event triage
-> repeated time-split evaluation
-> artifacts/system/<DATASET>/
```

## Commands

Full MSL system:

```bash
python run_system.py --config configs/system_msl_best.json
```

Quick SMAP system:

```bash
python run_system.py --config configs/system_smap_quick.json
```

Score-level stacking experiments:

```bash
python run_system.py --config configs/system_msl_score_stacking.json --output-dir artifacts/system/MSL_score_stacking
python run_system.py --config configs/system_msl_score_stacking_features_only.json --output-dir artifacts/system/MSL_score_stacking_features_only
```

Specialist-head experiment:

```bash
python run_system.py --config configs/system_msl_specialists.json --output-dir artifacts/system/MSL_specialists
```

## Current Results

MSL full stream with chunked SPARTAN, approximate Matrix Profile, Isolation Forest, and raw robust scores:

```text
mean precision: 0.700
mean recall: 0.428
mean F1: 0.527
best split F1: 0.556
```

MSL score-level stacking as a triage feature only:

```text
mean precision: 0.652
mean recall: 0.428
mean F1: 0.515
best split F1: 0.526
```

MSL specialist heads:

```text
mean precision: 0.652
mean recall: 0.428
mean F1: 0.515
best split F1: 0.526
```

SMAP quick 100k-sample run:

```text
mean precision: 0.213
mean recall: 0.626
mean F1: 0.276
best split F1: 0.444
```

## Why this matters

This system structure makes the project more credible:

- Every method is evaluated through the same protocol.
- New ideas become config changes or score modules, not disconnected scripts.
- Results are reproducible through saved config files.
- The architecture matches a real mission workflow: broad detection first, alert triage second.

## Adding a new method

To add a new anomaly signal:

1. Create a scorer under `src/space_anomaly_sentinel/`.
2. Return one normalized score array with length equal to the test stream.
3. Add a config flag under `scores`.
4. Add event features if the score should affect triage.
5. Run the same repeated time-split evaluation.

The method should not be accepted just because it sounds advanced. It should improve at least one useful operations metric:

- F1,
- precision,
- recall,
- detection latency,
- false alerts per stream segment.
