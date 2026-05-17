<div align="center">
  <h1>🚀 Space Anomaly Sentinel</h1>
  <p><b>Real-world anomaly detection architecture for spacecraft and rover telemetry</b></p>
</div>

Space missions produce continuous, high-dimensional telemetry: thermal gradients, power bus currents, reaction wheel speeds, and communication link margins. A subtle degradation in one subsystem can signal an impending failure long before a hard limit triggers a traditional alarm. 

**Space Anomaly Sentinel** is an end-to-end anomaly detection and hierarchical triage pipeline designed specifically for mission operations. By fusing robust statistical baselines, Symbolic AI, and ensemble machine learning techniques, it processes noisy, multi-channel time-series data to detect faults early while maintaining strict interpretability for ground control operators.

---

## 🧠 Architecture overview

This isn't a single black-box model. It's a pipeline that mirrors real-world triage:

1. **Signal Processing & Feature Extraction:** We compute robust rolling statistics (Median/MAD), rate-of-change, and persistence across individual channels.
2. **First-Stage Detection (High Recall):** We deploy parallel detectors to flag candidate events.
   - **Symbolic Novelty:** Using the SPARTAN algorithm to find structural changes in the time series.
   - **Multivariate Outliers:** Using Isolation Forests (iForest) to catch cross-channel covariance breakdowns.
   - **Pattern Mismatch:** Utilizing Approximate Matrix Profiles and k-Shape clustering to find time-domain shape irregularities.
3. **Second-Stage Triage (High Precision):** A meta-learner (Event Stacker) evaluates candidate events from the first stage, gating false positives and promoting genuine anomalies into actionable mission alerts.

This hierarchical approach ensures that when the system raises an alert, it can explicitly explain *why* (e.g., "Channel P-1 deviated structurally from its baseline, confirmed by an isolation forest outlier score of 0.82"), a critical requirement for trust in spaceflight operations.

---

## 🛰️ Validated on NASA telemetry

The system is built to process and evaluate against real spacecraft data. We benchmark heavily against the public [NASA Telemanom dataset](https://github.com/khundman/telemanom), specifically:

*   **MSL (Mars Science Laboratory - Curiosity Rover):** Complex surface operations, daily thermal cycles, and command-driven mode changes.
*   **SMAP (Soil Moisture Active Passive Satellite):** Orbital dynamics, attitude control, and power subsystem telemetry.

---

## 🚀 Quick start & demo

If you want to see the system in action immediately, run the interactive Mission Control demo. It simulates a ground operator's view, replaying MSL telemetry and generating live alerts, root-cause hypotheses, and HTML dashboards.

```bash
python run_mission_demo.py --dataset MSL
```

This will populate `artifacts/mission_control/MSL/` with interactive reports and a UI showcase.

For a simpler, synthetic data test:
```bash
python run_demo.py
```

---

## 🛠️ Usage guide

### 1. Running the core system
Execute the full, pre-configured pipeline against a specific dataset.

```bash
# Run the best-performing MSL configuration
python run_system.py --config configs/system_msl_best.json

# Quick test run on SMAP data
python run_system.py --config configs/system_smap_quick.json
```
*Outputs land in `artifacts/system/<DATASET>/`.*

### 2. Evaluating specific algorithms (Benchmarks)
We track performance (Precision, Recall, F1, Latency) across several standalone approaches before ensembling them.

**SPARTAN Symbolic Novelty:**
*(Requires cloning the official repo: `git clone https://github.com/TheDatumOrg/SPARTAN.git external/SPARTAN`)*
```bash
python run_spartan_benchmark.py --dataset MSL --max-channels 6
```

**Isolation Forest:**
```bash
python run_iforest_benchmark.py --dataset MSL --sweep
```

**Ensemble (SPARTAN + iForest):**
```bash
python run_spartan_iforest_ensemble.py --dataset MSL --max-channels 6 --sweep
```

### 3. Advanced Event Stacking (The current State-of-the-Art)
To run the full hierarchical triage pipeline (Candidate generation -> Feature Extraction -> Meta-classification):

```bash
# V2 Stacking with dynamic thresholding and Matrix Profile features
python run_event_stacking_v2.py --dataset MSL --max-channels 6 --limit-samples 50000 --sweep

# Full MSL run using chunked SPARTAN and k-Shape feature streams
python run_event_stacking_v2.py --dataset MSL --max-channels 6 --limit-samples 0 \
    --spartan-chunk-size 20000 --candidate-quantile 0.90 \
    --use-kshape --kshape-reference-windows 500 --kshape-clusters 6 --sweep
```

### 4. Running Ablation Studies
To understand the contribution of each component (e.g., "How much does adding Matrix Profile actually improve F1?"), run the suite runner:

```bash
python run_suite.py --suite configs/suites/msl_ablation_suite.json
```

---

## 📂 Project structure & documentation

Dive into the `docs/` folder for detailed write-ups on our findings, architectural decisions, and experiment results.

*   `docs/HIERARCHICAL_TRIAGE_ARCHITECTURE.md`: Deep dive into the two-stage detection design.
*   `docs/MISSION_CONTROL_COPILOT.md`: How the outputs map to a real mission control workflow.
*   `docs/EVENT_STACKING_V2_RESULTS.md`: Our latest benchmark metrics on the MSL dataset.
*   `docs/REAL_WORLD_MISSION_VALUE.md`: The operational context and "why this matters".

## 🚧 Roadmap

*   **Deep Learning Integration:** Introduce an LSTM/Transformer forecasting head to catch contextual anomalies (predictive vs. reactive).
*   **Subsystem Routing:** Automatically route alerts based on channel metadata (e.g., tagging an anomaly as a "Thermal Subsystem" issue).
*   **Streaming Inference:** Move from batch processing of `.npy`/`.csv` files to a live streaming architecture simulating real-time downlink.
