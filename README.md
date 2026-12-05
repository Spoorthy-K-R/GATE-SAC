# GATE-SAC

**Uncertainty-Gated Reinforcement Fine-Tuning for Safety-Critical Autonomous Driving**  
CSCE 642 (Deep Reinforcement Learning), Texas A\&M University — Spoorthy Kumbashi Raghavendra & Kritika Bansal

GATE-SAC fine-tunes a behavior-cloned (BC) driving policy on the real-world Waymo scenarios where BC fails, using MetaDrive and ScenarioNet. It pairs a 5-member dynamics ensemble with a cost-aware uncertainty gate and a safety-constrained SAC-Lagrangian agent whose cost critic learns strictly from real transitions.

Demo comparison video on held-out Waymo scenario `#445` (B0 vs. A3 vs. GATE-SAC): [`runs/videos/waymo_scen445_b0_vs_a3_vs_g.mp4`](runs/videos/waymo_scen445_b0_vs_a3_vs_g.mp4)

## Overview

1. **Demonstrations (`gate_sac/envs/expert.py`, `gate_sac/bc/collect.py`):** A closed-loop pure-pursuit + speed catch-up expert recovers steering and throttle commands from pose-only Waymo logs (98.2% success on 330 train scenes) and collects 10 passes per scene with DART noise ($\sigma=0.1$).
2. **BC & failure mining (`gate_sac/bc/`):** A 3×256 Gaussian MLP (`B0`) is trained on the demonstrations and evaluated on the training split to identify 107 failure scenes, which are sampled 70% of the time during RL.
3. **Cost-aware uncertainty gate (`gate_sac/models/ensemble.py`, `gate_sac/agents/rollout.py`):** Five 4×256 MLPs (top-3 elites) branch short imagined rollouts ($H \le 5$). Rollouts stop when normalized ensemble disagreement exceeds a running 80th-percentile threshold, except when a crash is predicted ($\hat{p}^c \ge 0.5$), keeping rare hazard warnings before terminating expansion.
4. **Safety-constrained SAC (`gate_sac/agents/sac_lag.py`):** Reward critics train on mixed real/imagined batches (50% → 85% real), while twin cost critics train and are queried strictly on real data. A PI controller ($K_d=0$, budget 0.15/episode) updates $\lambda_c$, and a decaying BC anchor keeps nominal driving stable.

### Main Results (Waymo 8-Shard Test & Failure Splits, 3 Seeds × 150k Steps)

| Method | Test Success (%) | Test OOR / km | Failure Recovery (%) | Failure OOR / km |
|---|---:|---:|---:|---:|
| B0 Behavior Cloning | 50.0 | 0.12 | 0.9 | 0.50 |
| B1 SAC (unconstrained) | 44.7 ± 6.1 | 0.86 ± 0.27 | 27.4 ± 3.8 | 1.07 ± 0.43 |
| B2 SAC-Lagrangian (model-free) | **55.3 ± 7.5** | 0.63 ± 0.16 | 35.5 ± 11.5 | 0.89 ± 0.31 |
| B3 MBPO ($H=3$ / $H=5$) | 49.6 / 48.0 | 0.97 / 0.60 | 37.7 / 34.3 | 0.87 / 0.87 |
| A1 Penalty only | 47.6 ± 3.2 | 0.79 ± 0.10 | 36.1 ± 5.5 | 0.72 ± 0.20 |
| A2 Gate only | 48.0 ± 1.4 | 0.49 ± 0.06 | **42.1 ± 3.2** | 0.54 ± 0.42 |
| A3 Gate + penalty (cost-unaware) | 43.9 ± 7.4 | 1.26 ± 1.04 | 35.8 ± 8.5 | 1.11 ± 0.93 |
| **G GATE-SAC (Ours)** | 49.6 ± 1.9 | **0.33 ± 0.19** | 40.5 ± 5.6 | **0.51 ± 0.28** |
| G-T GATE-SAC (round 4, width 512) | 50.8 ± 3.5 | 0.81 ± 0.50 | 34.3 ± 4.6 | 1.07 ± 0.48 |

---

## Folder Structure

```text
.
├── run_local.sh          # Executable runner for local eval, demo, and plotting (no HPRC)
├── requirements.txt      # Python dependencies (Python 3.10 or 3.11)
├── gate_sac/
│   ├── train.py          # RL / GATE-SAC training CLI
│   ├── envs/             # MetaDrive wrappers (scenario_env.py) and expert controller (expert.py)
│   ├── data/             # Train/test/failure split generator (splits.py)
│   ├── bc/               # Demo collection (collect.py), BC training (train_bc.py), failure mining
│   ├── models/           # Probabilistic MLP/GRU dynamics ensemble (ensemble.py)
│   ├── agents/           # SAC-Lagrangian learner (sac_lag.py) and gated rollouts (rollout.py)
│   └── eval/             # Closed-loop eval (evaluate.py), plotting (plot_results.py), video recorder
├── configs/              # YAML configs for base SAC, world model, and each ablation
├── splits/               # Frozen scenario split JSONs (waymo.json, highway.json, nuscenes_sample.json)
├── runs/
│   ├── bc/               # Pre-trained 3-frame Behavior Cloning policy (actor.pt)
│   ├── sweep/            # Final trained checkpoints (27 runs: 9 methods x 3 seeds)
│   ├── eval/             # Closed-loop test, failure, and checkpoint evaluation JSONs (71 files)
│   ├── hw/               # Procedural highway pilot runs and evals
│   └── videos/           # Side-by-side scenario #445 comparison video & GIF
├── scripts/hprc/         # SLURM scripts for TAMU HPRC sweeps
└── docs/                 # Proposal, literature survey, round-by-round analysis notes, and figures
```

---

## Running Locally (Without HPRC)

MetaDrive 0.4.3 requires **Python 3.10 or 3.11** (Python 3.12+ is not supported).

### 1. Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Download MetaDrive assets (includes 3 Waymo and 10 nuScenes sample scenes)
python -m metadrive.pull_asset
```

### 2. Quick Run (`./run_local.sh`)

```bash
# Evaluate bundled pre-trained policies (B0, B2, A3, G) on MetaDrive's 3 Waymo sample scenes (~20s)
./run_local.sh eval

# Run the full local pipeline end-to-end on MetaDrive's 10 nuScenes scenes (~1 min)
# (splits -> DART demos -> BC -> failure mining -> GATE-SAC fine-tuning -> eval)
./run_local.sh demo

# Regenerate the Waymo benchmark tables and figures from runs/eval and runs/sweep (~5s)
./run_local.sh plots
```

### 3. Running Individual Modules

```bash
# Create splits (accepts 'nuscenes', 'waymo', 'highway', or a local ScenarioNet Waymo path)
python -m gate_sac.data.splits --data nuscenes --out splits/local.json --test-frac 0.25

# Collect 3-frame DART demonstrations
python -m gate_sac.bc.collect --splits splits/local.json --split train \
    --config configs/g_gatesac.yaml --episodes-per-scenario 5 --noise-std 0.1 \
    --out runs/local_demo/demos.npz

# Train Behavior Cloning (B0) and mine failure scenes
python -m gate_sac.bc.train_bc --demos runs/local_demo/demos.npz \
    --config configs/g_gatesac.yaml --epochs 20 --seed 0 --out runs/local_demo/bc/actor.pt
python -m gate_sac.bc.mine_failures --splits splits/local.json \
    --config configs/g_gatesac.yaml --bc runs/local_demo/bc/actor.pt

# Train GATE-SAC (swap --config for b1_sac.yaml, b2_saclag.yaml, a1..a3, g_tuned.yaml)
python -m gate_sac.train --config configs/g_gatesac.yaml --splits splits/local.json \
    --demos runs/local_demo/demos.npz --bc runs/local_demo/bc/actor.pt \
    --seed 0 --total-steps 2000 --out runs/local_demo/g_s0

# Evaluate a saved checkpoint (must run in a separate process from training)
python -m gate_sac.eval.evaluate --splits splits/local.json --split test \
    --model runs/local_demo/g_s0/model_final.zip --out runs/local_demo/eval_test.json

# Render a side-by-side top-down driving video
python -m gate_sac.eval.record_video --data waymo --scenarios 0 1 2 \
    --config configs/g_gatesac.yaml --bc runs/bc/actor.pt --out-dir runs/local_demo/videos
```

### Full Waymo Dataset & HPRC (Optional)

To reproduce the full 412-scene Waymo benchmark, download 8 shards of Waymo Open Motion Dataset v1.2.0 (`training_20s`), convert them with `scenarionet` (`python -m scenarionet.convert_waymo`), point `"data_dir"` in `splits/waymo.json` to the converted directory, and run Steps 2–6 above or submit the SLURM scripts in `scripts/hprc/`.

### Notes

- MetaDrive allows only one simulator instance per Python process; always evaluate saved `.zip` checkpoints via `gate_sac.eval.evaluate` in a separate process.
- Steering convention: `+1.0` = left, `-1.0` = right; throttle/brake: `+1.0` = full throttle, `-1.0` = full brake.
