# Mission Control Copilot

## Purpose

The Mission Control Copilot turns the detector into a presentation-ready mission operations workflow.

It is not a separate model. It wraps the validated `run_system.py` pipeline and adds the artifacts a professor can inspect:

- a mission-control HTML dashboard,
- a portfolio showcase landing page,
- an interactive browser app with replay controls and alert drill-down,
- a structured replay JSON,
- a root-cause style copilot report,
- a portfolio case-study report,
- a local benchmark arena from cached system runs.

## Command

```bash
python run_mission_demo.py --dataset MSL
```

Optional SMAP quick run:

```bash
python run_mission_demo.py --dataset SMAP
```

Outputs are written under:

```text
artifacts/mission_control/<DATASET>/
```

## Generated Artifacts

| Artifact | Purpose |
| --- | --- |
| `portfolio_showcase.html` | First-open landing page for portfolio reviewers with metrics, architecture, links, pitch, alerts, and benchmark snapshot. |
| `mission_control_app.html` | Interactive browser demo with play/pause, sample scrubber, alert focus, telemetry cursor, evidence inspector, and benchmark table. |
| `mission_control_dashboard.html` | Visual replay of selected telemetry channels with expert anomaly windows and promoted alerts. |
| `mission_copilot_report.md` | Operator-facing summary with metrics, alert hypotheses, and artifact links. |
| `portfolio_case_study.md` | Portfolio-ready explanation of the problem, architecture, metrics, and talking points. |
| `mission_replay.json` | Machine-readable alert timeline for a live replay layer or future UI. |
| `benchmark_arena.md` | Ranking of cached system runs using event-level precision, recall, F1, alert count, and latency. |
| `alert_evidence.json` | Detector, channel, and temporal evidence for each promoted alert. |

## Current MSL Demo Result

The current validated MSL run promotes 6 mission alerts:

```text
precision: 0.8333
recall: 0.4167
F1: 0.5556
median detection latency: 0 samples
```

The benchmark arena also records experimental branches. The `system_msl_sota.json` DL+k-Shape run now executes successfully after the k-Shape batching fix, but it does not beat the default event triage config:

```text
system_msl_sota mean F1: 0.4409
system_msl_sota best F1: 0.4545
```

This is useful as a defensible negative result: adding a more complex score stream is not automatically better than a validated event-level triage workflow.

## What Makes It Strong

The demo emphasizes operational value instead of only model novelty:

- real spacecraft/rover telemetry arrays,
- event-level mission alerts instead of isolated point flags,
- evidence attached to every alert,
- root-cause hypotheses based on detector support and channel evidence,
- local benchmark positioning,
- one-command reproducibility.

## Notes

The root-cause text is deliberately conservative. If a channel has strong detector evidence but no simple robust univariate threshold crossing, the report describes it as contextual, shape, or multichannel evidence rather than overstating it as a single-channel spike.
