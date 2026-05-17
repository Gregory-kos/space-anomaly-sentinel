# k-Shape Feature Experiment

## What was tested

`tslearn` is available in the environment, so the project now supports real k-Shape clustering via:

```text
tslearn.clustering.KShape
```

k-Shape is used as an additional shape-clustering score stream:

1. sample normal train windows,
2. fit k-Shape clusters,
3. score test windows by distance to the nearest learned shape,
4. add k-Shape event features to the V2 stacker.

The current default is to use k-Shape as **features only**, not as a candidate generator. This worked better than using it to create extra candidates.

## Command

```bash
python run_event_stacking_v2.py \
  --dataset MSL \
  --max-channels 6 \
  --limit-samples 0 \
  --spartan-chunk-size 20000 \
  --candidate-quantile 0.90 \
  --use-kshape \
  --kshape-reference-windows 500 \
  --kshape-clusters 6 \
  --sweep
```

## Full MSL Result

```text
candidate events: 83
positive candidate events: 17
valid splits: 5

mean precision: 0.6524
mean recall: 0.4281
mean F1: 0.5151

best split: 0.70
best precision: 0.7143
best recall: 0.4167
best F1: 0.5263
```

## Comparison

| Method | Scope | Mean Precision | Mean Recall | Mean F1 | Best F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Event stacking V2 | MSL full stream | 0.6440 | 0.4138 | 0.5017 | 0.5263 |
| Event stacking V2 + k-Shape features | MSL full stream | 0.6524 | 0.4281 | 0.5151 | 0.5263 |

## Interpretation

k-Shape helped slightly on the full MSL repeated-split evaluation:

- mean F1 improved from `0.5017` to `0.5151`,
- mean precision and recall both increased slightly,
- best split F1 stayed the same.

This is a useful but modest improvement. k-Shape should stay as an optional feature stream, but it is not the main driver of performance. The strongest components are still:

- broad candidate generation,
- SPARTAN dynamic scoring,
- MP/iForest/raw support features,
- event-level learned triage.

## Next Tuning Ideas

- Try k-Shape with more reference windows, e.g. `1000` or `1500`.
- Try `8` or `10` clusters.
- Use k-Shape only on channels where shape variation is high.
- Add k-Shape cluster id entropy as an event feature.
