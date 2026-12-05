# GATE-SAC: Uncertainty-Gated Reinforcement Fine-Tuning for Safety-Critical Autonomous Driving

**GATE-SAC** (*Gated Adaptive Truncation and Ensemble Soft Actor-Critic*) is a model-based, safety-constrained reinforcement learning framework for fine-tuning behavior-cloned (BC) autonomous driving policies on real-world Waymo failure scenarios in **MetaDrive / ScenarioNet**.

**Authors:** Spoorthy Kumbashi Raghavendra & Kritika Bansal — CSCE 642 (Deep Reinforcement Learning), Texas A\&M University  
**Demo Video (Scenario #445 — B0 vs. A3 vs. GATE-SAC):** [`runs/videos/waymo_scen445_b0_vs_a3_vs_g.mp4`](runs/videos/waymo_scen445_b0_vs_a3_vs_g.mp4)  
**Docs:** [`docs/GATE-SAC-project-proposal.pdf`](docs/GATE-SAC-project-proposal.pdf) · [`docs/GATE-SAC-literature-survey.md`](docs/GATE-SAC-literature-survey.md) · [`docs/waymo_v3_analysis.md`](docs/waymo_v3_analysis.md)

---

## Architecture Overview

```mermaid
flowchart LR
    LOG["Waymo / ScenarioNet Logs<br/>(412 valid scenes)"] --> EXP["Log-Tracking Expert<br/>(Pure Pursuit + Catch-Up)"]
    EXP -->|"DART noisy rollouts"| DEMOS["Expert Demos<br/>(580k transitions, 3-frame)"]
    DEMOS --> BC["Behavior Cloning (B0)<br/>3×256 Squashed Gaussian MLP"]
    BC --> MINE["Failure Miner<br/>(107 / 330 train scenes)"]
    MINE -->|"70% failure / 30% train"| ENV["GateEnv (MetaDrive)<br/>483-D stacked obs"]
    BC -->|"actor init + BC anchor"| SAC["SACLag Learner<br/>Twin Q + Real-Only Twin Qc + PI λ_c"]
    DEMOS -->|"seed 750k buffer"| RB["CostReplayBuffer (Real)"]
    ENV <-->|"real steps + ep cost"| SAC
    ENV --> RB
    RB --> ENS["5-MLP Ensemble (top-3 elites)<br/>Δs, r, calibrated cost, done + u"]
    ENS --> GATE["Cost-Aware Gated Rollouts<br/>80th pct gate, λ_u = 0.05, H ≤ 5"]
    GATE -->|"mixed 50%→85% real"| SAC
```

---

## Main Results (Waymo 8-Shard Benchmark, 3 Seeds × 150k Steps)

| ID | Method | Lag | Model | $H$ | Gate | $\lambda_u$ | Cost-Aware | Test Success (%) | Test OOR / km | Failure Recovery (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** | Behavior Cloning | – | – | – | – | – | – | 50.0 | 0.12 | 0.9 |
| **B1** | SAC (unconstrained) | | | | | | | 44.7 ± 6.1 | 0.86 ± 0.27 | 27.4 ± 3.8 |
| **B2** | SAC-Lagrangian | ✓ | | | | | | **55.3 ± 7.5** | 0.63 ± 0.16 | 35.5 ± 11.5 |
| **B3** | Fixed-horizon MBPO | ✓ | ✓ | 3 / 5 | | | | 49.6 / 48.0 | 0.97 / 0.60 | 37.7 / 34.3 |
| **A1** | Penalty only | ✓ | ✓ | 5 | | 0.05 | | 47.6 ± 3.2 | 0.79 ± 0.10 | 36.1 ± 5.5 |
| **A2** | Gate only | ✓ | ✓ | ≤ 5 | ✓ | | | 48.0 ± 1.4 | 0.49 ± 0.06 | **42.1 ± 3.2** |
| **A3** | Cost-unaware gate | ✓ | ✓ | ≤ 5 | ✓ | 0.05 | | 43.9 ± 7.4 | 1.26 ± 1.04 | 35.8 ± 8.5 |
| **G** | **GATE-SAC (Ours)** | ✓ | ✓ | ≤ 5 | ✓ | 0.05 | ✓ | 49.6 ± 1.9 | **0.33 ± 0.19** | 40.5 ± 5.6 |
| **G-T** | GATE-SAC (round 4, width 512) | ✓ | ✓ | ≤ 3 | ✓ | 0.01 | ✓ | 50.8 ± 3.5 | 0.81 ± 0.50 | 34.3 ± 4.6 |

---

## Repository Layout

| Path | Description |
|---|---|
| [`run_local.sh`](run_local.sh) | Executable script to run local evaluation, an end-to-end demo, or figure generation without HPRC. |
| [`requirements.txt`](requirements.txt) | Python dependencies (`metadrive-simulator==0.4.3`, PyTorch, SB3, etc.; Python 3.10 or 3.11). |
| [`gate_sac/envs/scenario_env.py`](gate_sac/envs/scenario_env.py) | `GateScenarioEnv` (decoupled progress/lane reward and binary safety cost) and `GateEnv` (3-frame stack + metrics). |
| [`gate_sac/envs/expert.py`](gate_sac/envs/expert.py) | `LogTrackingExpert`: pure-pursuit steering + speed/position catch-up controller for pose-only logs. |
| [`gate_sac/data/splits.py`](gate_sac/data/splits.py) | Generates deterministic `train` / `test` / `failure` splits (drops stationary ego scenes `< 20m`). |
| [`gate_sac/bc/`](gate_sac/bc/) | DART demo collection (`collect.py`), BC training (`train_bc.py`), and BC failure mining (`mine_failures.py`). |
| [`gate_sac/models/ensemble.py`](gate_sac/models/ensemble.py) | 5-member probabilistic MLP (and GRU) ensemble with top-3 elite selection and prior-debiased cost head. |
| [`gate_sac/agents/rollout.py`](gate_sac/agents/rollout.py) | Branched rollouts with EMA percentile gating, cost-aware hazard retention, and clamped MOPO penalty. |
| [`gate_sac/agents/sac_lag.py`](gate_sac/agents/sac_lag.py) | `SACLag` + `CostReplayBuffer`: twin $Q$ (mixed), real-only twin $Q^c$, PI multiplier $\lambda_c$, and decaying BC anchor. |
| [`gate_sac/train.py`](gate_sac/train.py) | CLI entry point for training any config × seed with checkpointing and CSV/TensorBoard logs. |
| [`gate_sac/eval/`](gate_sac/eval/) | Closed-loop evaluator (`evaluate.py`), figure plotter (`plot_results.py`), and video recorder (`record_video.py`). |
| [`configs/`](configs/) | Hierarchical YAML configs (`base.yaml`, `model_base.yaml`, and every baseline/ablation). |
| [`splits/`](splits/) | Frozen JSON splits (`waymo.json`, `highway.json`, `nuscenes_sample.json`). |
| [`runs/`](runs/) | Pre-trained BC weights (`bc/`), 27 final checkpoints (`sweep/`), 71 eval JSONs (`eval/`), highway pilot (`hw/`), and demo video (`videos/`). |
| [`scripts/hprc/`](scripts/hprc/) | Optional TAMU HPRC SLURM scripts (`sweep.slurm`, `eval_sweep.slurm`, `hw_sweep.slurm`). |
| [`docs/`](docs/) | Proposal, literature survey, round-by-round analysis notes, and generated figures (`docs/figures/`). |

---

## Setup & Running Locally (Without HPRC)

> **Note:** `metadrive-simulator==0.4.3` requires **Python 3.10 or 3.11** (Python 3.12+ is not supported).

### 1. Environment Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Download MetaDrive assets (includes 3 Waymo and 10 nuScenes sample scenarios)
python -m metadrive.pull_asset
```

### 2. Quick Run (`./run_local.sh`)

```bash
# Evaluate included pre-trained policies (B0, B2, A3, G) on MetaDrive's 3 bundled Waymo scenes (~20s)
./run_local.sh eval

# Run the complete pipeline locally on MetaDrive's 10 bundled nuScenes scenes (~1 min)
# (splits -> DART demos -> BC -> failure mining -> GATE-SAC training -> eval)
./run_local.sh demo

# Regenerate evaluation tables and plots in docs/figures/ from runs/eval and runs/sweep (~5s)
./run_local.sh plots
```

### 3. Step-by-Step Local CLI

```bash
# 1. Create splits ('nuscenes', 'waymo', 'highway', or a local ScenarioNet Waymo directory)
python -m gate_sac.data.splits --data nuscenes --out splits/local.json --test-frac 0.25

# 2. Collect 3-frame DART expert demonstrations
python -m gate_sac.bc.collect --splits splits/local.json --split train \
    --config configs/g_gatesac.yaml --episodes-per-scenario 5 --noise-std 0.1 \
    --out runs/local_demo/demos.npz

# 3. Train Behavior Cloning (B0) and mine failure scenarios
python -m gate_sac.bc.train_bc --demos runs/local_demo/demos.npz \
    --config configs/g_gatesac.yaml --epochs 20 --seed 0 --out runs/local_demo/bc/actor.pt
python -m gate_sac.bc.mine_failures --splits splits/local.json \
    --config configs/g_gatesac.yaml --bc runs/local_demo/bc/actor.pt

# 4. Train GATE-SAC (swap --config for configs/b1_sac.yaml, b2_saclag.yaml, a1..a3, g_tuned.yaml)
python -m gate_sac.train --config configs/g_gatesac.yaml --splits splits/local.json \
    --demos runs/local_demo/demos.npz --bc runs/local_demo/bc/actor.pt \
    --seed 0 --total-steps 2000 --out runs/local_demo/g_s0

# 5. Evaluate a saved checkpoint (separate process from training)
python -m gate_sac.eval.evaluate --splits splits/local.json --split test \
    --model runs/local_demo/g_s0/model_final.zip --out runs/local_demo/eval_test.json

# 6. Render a side-by-side top-down driving video
python -m gate_sac.eval.record_video --data waymo --scenarios 0 1 2 \
    --config configs/g_gatesac.yaml --bc runs/bc/actor.pt --out-dir runs/local_demo/videos
```

---

## Full Waymo Benchmark & Optional HPRC Usage

To run on the full 412-scene Waymo split, download 8 shards of Waymo Open Motion Dataset v1.2.0 (`training_20s`), convert them with ScenarioNet (`python -m scenarionet.convert_waymo`), update `"data_dir"` in `splits/waymo.json` to your local directory, and run the pipeline above or submit the SLURM array scripts in [`scripts/hprc/`](scripts/hprc/).

## Notes

- **Single simulator per process:** MetaDrive allows only one environment per Python process—always evaluate saved `.zip` checkpoints in a separate process via `gate_sac.eval.evaluate`.
- **Steering convention:** Action dimension 0 is `+1.0 = left`, `-1.0 = right`; dimension 1 is `+1.0 = throttle`, `-1.0 = brake`.
- **Logged metrics:** Training writes `progress.csv` and TensorBoard logs (`episode/*`, `train/*`, `model/*`) under `--out`.
