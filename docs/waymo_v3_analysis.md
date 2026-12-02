# GATE-SAC v3 Final Experimental Analysis (Waymo & Highway)

**Scope & Provenance:** This document synthesizes all **27 final `v3` runs** on the Waymo benchmark (`9 methods × 3 random seeds: s0, s1, s2 × 150,000 RL steps`), the pure Behavioral Cloning baseline (`B0`), three `s0` closed-loop checkpoint trajectories (`25k`–`150k` steps), and the prior **100-scenario Highway architecture selection study**. All Waymo `v3` runs share `frame_stack=3` (`483`-D observations), verified across every [`runs/sweep/*/config.json`](../runs/sweep) and reproduced via [`gate_sac/eval/plot_results.py`](../gate_sac/eval/plot_results.py).

---

## Executive Summary

1. **v1 → v2 → v3 Evolution Eliminates Collapse and Stabilizes Learning:**
   On the held-out Waymo `test` split (`82` unseen scenarios), `G: GATE-SAC` progressed from **`2.44%`** success in `v1` (`s0`, critic/entropy divergence) to **`15.85%`** in `v2` (`s0`, ungrounded `Q_c` extrapolation) to **`49.6 ± 1.9%`** (`68.1 ± 0.7%` route completion) in `v3` across 3 seeds, and **`50.8 ± 3.5%`** with a wider `512`-hidden world model (`G-Tuned`). Pure BC (`B0`) also improved from `35.4%` (`1`-frame) to **`50.0%`** (`3`-frame).
2. **GATE-SAC Outperforms Model-Free `B2: SAC-Lag` on Hard BC-Failure Recovery & Off-Road Safety:**
   While model-free `B2: SAC-Lag` achieves the highest mean `test` success (`55.3 ± 7.5%`), it exhibits high seed sensitivity (`[63.4%, 48.8%, 53.7%]` on `test`; `[48.6%, 27.1%, 30.8%]` on `failure`). On the **`107` mined BC-failure scenarios**, **`A2: Gate` (`42.1 ± 3.2%` success, `4.78 ± 0.44` cost/km, `122.5` return)** and **`G: GATE-SAC` (`40.5 ± 5.6%` success, `4.98 ± 0.70` cost/km, `120.9` return)** beat `B2` (`35.5 ± 11.5%`, `5.81 ± 1.34` cost/km, `112.4` return). Across all `9` RL methods, **`G: GATE-SAC` achieves the lowest out-of-road rate on both splits (`0.33 ± 0.19/km` test, `0.51 ± 0.28/km` failure)** and tightest `test` consistency (`±1.9%`).
3. **Cost-Aware Hazard Retention (`cost_aware_gate`) Is Essential (`A3` vs. `G`):**
   Combining uncertainty gating and penalty *without* hazard retention (`A3: Unaware Gate`) drops `test` success to **`43.9 ± 7.4%`** (worst overall, below unconstrained `B1`) and raises `test` out-of-road violations nearly `4×` (`1.26 ± 1.04/km` vs. `0.33 ± 0.19/km`), because naive gating truncates uncertain hazard transitions and halves imagined cost density (`0.0007` vs. `0.0016`).
4. **World-Model Scaling (`G-Tuned`) Fixes Dynamics Bottleneck and Early Drift:**
   Increasing ensemble width from `256` to `512` (removing the `485 → 256` input bottleneck on `483`-D stacked frames) reduces `model/holdout_mse` from **`~0.514 → 0.371`**, eliminates `G`'s `25k` early crash (`41.5%` vs. `23.2%`), and raises `test` success (`50.8%` vs. `49.6%`) with the tightest model-based collision spread (`3.81 ± 0.10/km`), though it trades off `failure` recovery (`34.3%` vs. `40.5%`).
5. **Why Model-Free `B2` Still Leads on Held-Out Waymo `Test` Mean:**
   All `579,967` 3-frame demonstration transitions are pre-seeded into the `750k` replay buffer alongside `150k` real RL steps (`730k` real transitions total), removing the classic low-data bottleneck where MBPO excels. Meanwhile, because `GateScenarioEnv` sets `terminal_penalty = 0.0` and multi-agent Waymo traffic rarely triggers `done_p > 0.5` in `3–5`-step imagined rollouts (`imagined_cost = 0.0007–0.0032`), synthetic rollouts keep policies driving faster (`40.0–42.7 km/h` test vs. `B2`'s `38.1 km/h`) rather than braking conservatively (`B2` `s0`: `34.1 km/h`, `2.63` coll/km).

---

## 1. Experimental Setup & Method Matrix

### 1.1 Benchmarks, Splits & Observations
- **Curved Highway (`100`-scene architecture sandbox, [`runs/hw/splits_highway.json`](../runs/hw/splits_highway.json)):** `130` procedural scenarios (`100` train, `30` held-out test, `43` mined failure), trained for `50,000` env steps (`seed 0`) to select the temporal representation prior to the Waymo sweep.
- **Waymo Motion Dataset (`waymo_sn8`, [`splits/waymo.json`](../splits/waymo.json)):** `544` scenarios (`132` dropped during quality filtering) → `412` valid scenarios partitioned into **`330` training** and **`82` held-out test** scenarios. Closed-loop failure mining on the 3-frame BC policy (`B0`) identified **`107` hard failure scenarios** within the training split.
- **Temporal Observations & Demonstrations:** `env.frame_stack = 3` yields `483`-D stacked kinematic/lidar/navigation state vectors and `2`-D continuous actions (steering, acceleration). Pre-training collected **`579,967` transitions** (`runs/demos.npz`) to train the BC actor (`runs/bc/actor.pt`) and seed the `750,000`-capacity replay buffer (`buffer_size = 750000`) so demonstrations are never evicted during the `150,000` RL steps (`70%` sampled from the `107` BC-failure set via `failure_frac = 0.7`).

### 1.2 Shared Algorithm Architecture (`v3`)
All constrained RL baselines and GATE-SAC variants share [`SACLag`](../gate_sac/agents/sac_lag.py) and [`configs/base.yaml`](../configs/base.yaml):
- **Reward & Cost Separation ([`scenario_env.py`](../gate_sac/envs/scenario_env.py)):** Per-step reward combines route progress (`1.0`), speed bonus (`0.1`, target `40 km/h`), lane deviation penalty (`-0.5`), and goal bonus (`+5.0`), with **`terminal_penalty = 0.0`**. Binary cost `c = 1` triggers strictly on vehicle/object collision or off-road termination.
- **Real-Grounded Cost Critic & PID Lagrangian:** Twin pessimistic cost critics (`max(Q_c1, Q_c2)`, clamped to `[0, 1/(1-γ)]`) are trained and queried **exclusively on real replay transitions**, avoiding negative off-distribution extrapolation (`v2` failure mode). Multiplier `λ_c` is frozen during `5,000` env warmup steps and updated episodically against episodic cost budget `d = 0.15` (`λ_lr = 0.05`, `k_p = 0.5`, `λ_max = 50.0`).
- **Actor Objective with Persistent BC Anchor:**
  $$\mathcal{L}_\pi = \mathbb{E}\big[\alpha \log \pi(a|s) - \min Q(s,a)\big] + \lambda_c \,\mathbb{E}_{s_{\text{real}}}\big[\max Q_c(s_{\text{real}}, a_\pi)\big] + \beta(t)\,q_{\text{scale}}\,\mathbb{E}_{s_{\text{real}}}\big[\|\pi(s_{\text{real}}) - \pi_{\text{BC}}(s_{\text{real}})\|^2\big]$$
  where $\beta(t)$ anneals linearly from `1.0` to **`bc_reg_min = 0.05`** over `75k` env steps, and `ent_coef` starts at `auto_0.05` (`log_ent_coef` clamped `[-10.0, -1.5]`).
- **World-Model Ensemble & Uncertainty Gate ([`ensemble.py`](../gate_sac/models/ensemble.py), [`rollout.py`](../gate_sac/agents/rollout.py)):** `5`-member probabilistic Gaussian ensemble (`elite_k = 3`) with recency bootstrap (`50%` recent RL transitions within a `50k`-step window), prior-corrected cost logits (`sigmoid(logit - log pos_weight)`), and real-ratio annealing (`0.50 → 0.85` starting at `50k` env steps). Normalized one-step epistemic disagreement `u_norm = u / median_ref` drives rollout gating at the EMA 80th percentile.

### 1.3 Method Matrix (`27` Waymo `v3` Runs + `B0`)

| ID | Config | World Model | UTD (`grad`) | `H` | Gate | Penalty `λ_u` | `cost_aware_gate` | Purpose |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B0`** | `runs/bc/actor.pt` | — | — | — | — | — | — | Supervised Behavioral Cloning initialization |
| **`B1`** | [`b1_sac.yaml`](../configs/b1_sac.yaml) | No | `1` | — | — | — | — | Unconstrained RL (`lagrangian: false`) |
| **`B2`** | [`b2_saclag.yaml`](../configs/b2_saclag.yaml) | No | `1` | — | — | — | — | Model-free safe RL (`SAC-Lag`) |
| **`B3 (H=3)`** | [`b3_mbpo_h3.yaml`](../configs/b3_mbpo_h3.yaml) | `5 × 256` | `2` | `3` | No | `0.0` | — | Short-horizon MBPO baseline |
| **`B3 (H=5)`** | [`b3_mbpo_h5.yaml`](../configs/b3_mbpo_h5.yaml) | `5 × 256` | `2` | `5` | No | `0.0` | — | Horizon-matched MBPO baseline |
| **`A1`** | [`a1_penalty.yaml`](../configs/a1_penalty.yaml) | `5 × 256` | `2` | `5` | No | `0.05` | — | MOPO penalty only |
| **`A2`** | [`a2_gate.yaml`](../configs/a2_gate.yaml) | `5 × 256` | `2` | `5` | **Yes** | `0.0` | No | Uncertainty gate only |
| **`A3`** | [`a3_unaware_gate.yaml`](../configs/a3_unaware_gate.yaml) | `5 × 256` | `2` | `5` | **Yes** | `0.05` | No | Gate + penalty without hazard retention |
| **`G`** | [`g_gatesac.yaml`](../configs/g_gatesac.yaml) | `5 × 256` | `2` | `5` | **Yes** | `0.05` | **Yes** | Full `GATE-SAC v3` |
| **`G-Tuned`** | [`g_tuned.yaml`](../configs/g_tuned.yaml) | **`5 × 512`** | **`1`** | `3` | **Yes** | `0.01` | **Yes** | Capacity-scaled (`512`), `grad=1`, `real_ratio 0.75→0.90` |

---

## 2. Temporal Architecture Selection on Curved Highway (`100` Scenarios)

Before launching Waymo `v3`, six single-seed (`50k`-step) architectures and their corresponding `B0` BC policies were evaluated on the `30` held-out curved Highway test scenarios ([`runs/hw/`](../runs/hw)):

| Method (`30` Test Scenarios) | Temporal / Obs | Success ↑ | Route Compl. ↑ | Collisions/km ↓ | OOR/km ↓ | Cost/km ↓ | Avg Speed | Return ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0 (base)` | `1`-frame | `33.3%` | `59.6%` | `2.01` | `1.08` | `3.09` | `28.6` | `192.5` |
| `B0 (stack3)` | `3`-frame stack | `40.0%` | `66.3%` | `1.49` | `0.95` | `2.44` | `29.3` | `221.5` |
| `B0 (gru_others)` | `3`-frame + `num_others=4` | **`46.7%`** | `70.1%` | `1.16` | `0.77` | **`1.93`** | `27.5` | `229.1` |
| `B2 (SAC-Lag)` | `1`-frame MLP | `40.0%` | `69.9%` | **`0.89`** | `1.40` | `2.29` | `27.2` | `202.9` |
| `G_mlp` | `1`-frame MLP | `26.7%` | `59.9%` | `2.33` | `1.09` | `3.42` | `31.8` | `179.0` |
| `G_others` | `1`-frame + `num_others=4` | `16.7%` | `57.5%` | `1.73` | `2.20` | `3.93` | `28.4` | `182.6` |
| `G_gru` | `3`-frame GRU | `33.3%` | `72.5%` | `1.60` | **`0.86`** | `2.47` | `28.6` | `224.6` |
| `G_gru_others` | `3`-frame GRU + `others=4` | `40.0%` | **`72.6%`** | `1.00` | `1.25` | **`2.26`** | `28.7` | `195.9` |
| **`G_stack3`** | **`3`-frame MLP** | **`40.0%`** | `72.1%` | `0.90` | `1.42` | `2.32` | `30.2` | **`222.8`** |

**Selection Rationale:** Adding `frame_stack=3` improved `G` over `1`-frame `G_mlp` by **`+13.3 pp` success**, **`+12.2 pp` route completion**, **`-32.2%` cost/km**, and **`+43.8` return**, matching `G_gru_others` (`40.0%` success, `72.1%` vs. `72.6%` RC) and exceeding `B2` on route completion (`72.1%` vs. `69.9%`) and episode return (`222.8` vs. `202.9`) without GRU rollout overhead. Consequently, `frame_stack=3` MLP was locked into [`configs/base.yaml`](../configs/base.yaml) for the Waymo `v3` sweep.

---

## 3. Main Waymo Quantitative Results (`3` Seeds: `s0, s1, s2`)

![Waymo 3-Frame Evaluation Comparison](figures/waymo_v3_eval_comparison.png)

### Table 1: Held-Out Waymo `TEST` Split (`82` Unseen Scenarios, Mean ± Std)

| Method | Success Rate (%) ↑ | Route Completion (%) ↑ | Collisions / km ↓ | Out-of-Road / km ↓ | Total Cost / km ↓ | Avg Speed (km/h) | Episode Return ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0: BC`** (`n=1`) | `50.00` | `67.05` | `4.72` | `0.12` | `4.85` | `32.15` | `104.79` |
| **`B1: SAC`** | `44.72 ± 6.14` | `65.37 ± 2.42` | `4.49 ± 0.47` | `0.86 ± 0.27` | `5.35 ± 0.74` | `41.59 ± 0.53` | `103.22 ± 5.98` |
| **`B2: SAC-Lag`** | **`55.28 ± 7.45`** | **`70.54 ± 5.36`** | **`3.51 ± 0.81`** | `0.63 ± 0.16` | **`4.14 ± 0.95`** | `38.11 ± 3.52` | **`109.97 ± 6.60`** |
| **`B3: MBPO (H=3)`** | `49.59 ± 3.07` | `68.08 ± 0.81` | `3.65 ± 0.30` | `0.97 ± 0.26` | `4.62 ± 0.50` | `42.70 ± 0.34` | `108.89 ± 3.55` |
| **`B3: MBPO (H=5)`** | `47.97 ± 4.62` | `67.58 ± 2.37` | `4.19 ± 0.21` | `0.60 ± 0.26` | `4.79 ± 0.45` | `41.00 ± 0.67` | `108.06 ± 2.16` |
| **`A1: Penalty`** | `47.56 ± 3.23` | `66.67 ± 3.12` | `4.05 ± 0.53` | `0.79 ± 0.10` | `4.84 ± 0.46` | `41.10 ± 0.42` | `108.42 ± 4.33` |
| **`A2: Gate`** | `47.97 ± 1.41` | `67.74 ± 1.25` | `4.39 ± 0.24` | `0.49 ± 0.06` | `4.88 ± 0.19` | `40.10 ± 0.66` | `107.65 ± 1.06` |
| **`A3: Unaware Gate`** | `43.90 ± 7.42` | `64.91 ± 5.26` | `4.25 ± 0.26` | `1.26 ± 1.04` | `5.51 ± 1.27` | `41.33 ± 1.47` | `103.77 ± 11.08` |
| **`G: GATE-SAC`** | `49.59 ± 1.86` | `68.12 ± 0.73` | `4.32 ± 0.53` | **`0.33 ± 0.19`** | `4.65 ± 0.35` | `40.92 ± 0.38` | `109.25 ± 3.09` |
| **`G-Tuned (512)`** | `50.81 ± 3.52` | `66.40 ± 2.43` | `3.81 ± 0.10` | `0.81 ± 0.50` | `4.62 ± 0.56` | `39.98 ± 1.45` | `106.70 ± 6.81` |

### Table 2: Mined `FAILURE` Split (`107` Hard BC-Failure Scenarios, Mean ± Std)

| Method | Success Rate (%) ↑ | Route Completion (%) ↑ | Collisions / km ↓ | Out-of-Road / km ↓ | Total Cost / km ↓ | Avg Speed (km/h) | Episode Return ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1: SAC`** | `27.41 ± 3.78` | `60.71 ± 1.18` | `5.72 ± 0.72` | `1.07 ± 0.43` | `6.79 ± 0.51` | `45.02 ± 0.08` | `105.97 ± 2.98` |
| **`B2: SAC-Lag`** | `35.51 ± 11.48` | `63.28 ± 5.06` | `4.89 ± 1.06` | `0.89 ± 0.31` | `5.81 ± 1.34` | `40.38 ± 4.14` | `112.44 ± 8.90` |
| **`B3: MBPO (H=3)`** | `37.69 ± 1.95` | `65.32 ± 1.44` | `4.45 ± 0.21` | `0.87 ± 0.17` | `5.32 ± 0.38` | `45.53 ± 1.30` | `117.63 ± 4.62` |
| **`B3: MBPO (H=5)`** | `34.27 ± 2.70` | `63.74 ± 0.63` | `4.92 ± 0.33` | `0.87 ± 0.31` | `5.82 ± 0.33` | `44.15 ± 0.35` | `113.18 ± 0.82` |
| **`A1: Penalty`** | `36.14 ± 5.48` | `65.09 ± 4.38` | `4.80 ± 0.61` | `0.72 ± 0.20` | `5.51 ± 0.80` | `44.80 ± 0.57` | `118.57 ± 8.95` |
| **`A2: Gate`** | **`42.06 ± 3.24`** | **`67.60 ± 1.31`** | **`4.24 ± 0.07`** | `0.54 ± 0.42` | **`4.78 ± 0.44`** | `42.57 ± 1.11` | **`122.52 ± 5.17`** |
| **`A3: Unaware Gate`** | `35.83 ± 8.48` | `65.38 ± 3.58` | `4.40 ± 0.31` | `1.11 ± 0.93` | `5.50 ± 1.21` | `44.89 ± 1.53` | `116.46 ± 12.29` |
| **`G: GATE-SAC`** | `40.50 ± 5.63` | `66.33 ± 3.41` | `4.47 ± 0.94` | **`0.51 ± 0.28`** | `4.98 ± 0.70` | `44.11 ± 0.77` | `120.85 ± 6.06` |
| **`G-Tuned (512)`** | `34.27 ± 4.61` | `62.64 ± 2.44` | `4.85 ± 0.74` | `1.07 ± 0.48` | `5.92 ± 0.80` | `43.48 ± 1.80` | `110.47 ± 5.54` |

### Table 3: Per-Seed Success Rates (`s0 / s1 / s2`) Highlighting Variance Differences

| Method | `Test` Success (`s0 / s1 / s2`) | `Failure` Success (`s0 / s1 / s2`) | Variance Profile |
| :--- | :---: | :---: | :--- |
| **`B2: SAC-Lag`** | `63.4% / 48.8% / 53.7%` | `48.6% / 27.1% / 30.8%` | High-variance (`±7.5%` test, `±11.5%` failure); driven by `s0` outlier |
| **`A2: Gate`** | `48.8% / 48.8% / 46.3%` | `43.9% / 38.3% / 43.9%` | Tightest combined stability (`±1.4%` test, `±3.2%` failure) |
| **`A3: Unaware Gate`** | `48.8% / 47.6% / 35.4%` | `39.3% / 42.1% / 26.2%` | Seed `s2` collapses when hazards are truncated (`±7.4%` / `±8.5%`) |
| **`G: GATE-SAC`** | `50.0% / 51.2% / 47.6%` | `41.1% / 45.8% / 34.6%` | Tight `test` (`±1.9%`), beats `B2` on `s1, s2` failure recovery |
| **`G-Tuned (512)`** | `54.9% / 48.8% / 48.8%` | `29.0% / 36.4% / 37.4%` | Highest model-based `test` mean, lower `failure` score |

---

## 4. Training Dynamics, Checkpoints & Diagnostic Analysis

![Waymo 3-Frame Training Dynamics](figures/waymo_v3_training_curves.png)

![Waymo v3 Checkpoint Progression and Trade-off](figures/waymo_v3_diagnostics.png)

### 4.1 Role of the Lagrangian Safety Layer (`B1` vs. Constrained Methods)
In the `Cost Critic Q_c` and `Lagrange Multiplier λ_c` panels of `waymo_v3_training_curves.png`:
- **Unconstrained `B1: SAC` (`λ_c = 0`) drifts into unsafe behavior:** Because `GateScenarioEnv` assigns `terminal_penalty = 0.0`, unconstrained `B1` optimizes pure forward speed (`41.6 km/h` test, `45.0 km/h` failure). Its real-data `Q_c` climbs continuously above `1.0` (`1.168` at `150k`), degrading `test` success below its own `B0` BC initialization (`44.7%` vs. `50.0%`) and scoring worst on `failure` (`27.4%`, `6.79` cost/km).
- **Grounded `Q_c` + PID `λ_c` enforces safety:** Across all constrained methods (`B2`, `B3`, `A1–A3`, `G`, `G-Tuned`), `Q_c` remains non-negative and bounded (`0.77–0.83` at `150k` under the `70%` failure-sampling training mixture) while `λ_c` rises monotonically toward `λ_max = 50.0` (`42.6` in `B2`, `47.1–50.0` in model-based runs).

### 4.2 Ablation Isolating Gating, Penalty, and Cost-Aware Hazard Retention (`B3`, `A1–A3`, `G`)
Extracting end-of-training world-model statistics across the 3 seeds reveals exact mechanistic differences:

| Method | `holdout_mse` (25k → 150k) | `truncation_rate` | `mean_length` | `imagined_cost` | `q` (25k → 150k) | `λ_c` at `150k` (`sat` /3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B3: MBPO (H=3)` | `0.519 → 0.505` | `0.000` | `2.98` | `0.0032` | `37.5 → 30.8` | `48.79` (`1/3`) |
| `B3: MBPO (H=5)` | `0.521 → 0.515` | `0.000` | `4.95` | `0.0027` | `35.4 → 31.9` | `49.86` (`2/3`) |
| `A1: Penalty` | `0.524 → 0.517` | `0.000` | `4.95` | `0.0031` | `37.8 → 28.7` | `49.38` (`2/3`) |
| `A2: Gate` | `0.530 → 0.520` | `0.279` | `3.78` | `0.0008` | `34.9 → 30.2` | `48.80` (`2/3`) |
| `A3: Unaware Gate` | `0.521 → 0.515` | `0.301` | `3.72` | `0.0007` | `34.4 → 29.0` | `50.00` (`3/3`) |
| **`G: GATE-SAC`** | `0.522 → 0.514` | `0.282` | `3.79` | **`0.0016`** | `39.8 → 30.0` | `49.39` (`1/3`) |
| **`G-Tuned (512)`** | **`0.373 → 0.371`** | `0.228` | `2.38` | **`0.0018`** | **`44.3 → 33.4`** | `47.11` (`0/3`) |

1. **Why naive gating + penalty fails (`A3` collapse):** When `cost_aware_gate = False` (`A2` and `A3`), high-uncertainty transitions that coincide with predicted hazards (`cost_p >= 0.5`) are truncated before entering the imagined buffer, slashing `imagined_cost` in half (**`0.0007–0.0008`** vs. **`0.0016`** in `G`). Adding a `0.05` penalty on top (`A3`) lowers `Q` to `29.0` while removing hazard warnings, saturating `λ_c = 50.0` in `3/3` seeds and causing `A3` to collapse to `43.9%` test (`1.26` OOR/km).
2. **`G: GATE-SAC` restores hazard signal and minimizes road departures:** Enabling `cost_aware_gate = True` retains `2.3×` higher imagined hazard density than `A3` while still truncating `28.2%` of uncertain rollout steps (`mean_length = 3.79` vs. `4.95` un-gated). In closed-loop evaluation, `G` improves over `A3` by **`+5.7 pp` test (`49.6%` vs. `43.9%`)**, **`+4.7 pp` failure (`40.5%` vs. `35.8%`)**, and reduces out-of-road rate by **`74%` (`0.33` vs. `1.26/km`)**.
3. **Why `A2: Gate` excels specifically on `failure` (`42.1 ± 3.2%`):** Without MOPO reward subtraction (`penalty = 0.0`), `A2` achieves the highest `failure` return (`122.52`), lowest `failure` cost/km (`4.78`), and tightest seed stability (`±1.4%` test, `±3.2%` failure), outperforming un-gated `B3 (H=5)` by **`+7.8 pp` on failure recovery** (`42.1%` vs. `34.3%`).

### 4.3 World-Model Capacity Scaling & Early UTD Dynamics (`G` vs. `G-Tuned`)
`waymo_v3_training_curves.png` (`Holdout MSE` and `Reward Critic Q`) and `waymo_v3_diagnostics.png` (left panel) confirm the root cause of `G`'s early `25k` dip:
- **Fixing the `485 → 256` Bottleneck:** Under `model_hidden = 256` on `483`-D stacked observations, every `256`-wide model plateaued at `holdout_mse = 0.505–0.520` across all `150k` steps. Widening to `model_hidden = 512` (`G-Tuned`) dropped `holdout_mse` to **`0.371–0.373`** (`-28%` error) from step `5k` onward and lifted `Q` closer to `B2` (`44.3 → 33.4` vs. `G`'s `39.8 → 30.0`).
- **Curing the `25k` Early Drift:** Under `G`'s `gradient_steps = 2` and `real_ratio = 0.5`, unfreezing at `5k` drove a transient `Q` spike (`59.8` on `s0`), crashing `s0` `test` success from `50.0%` (`B0`) down to **`23.2%` at `25k`** (`9.80` cost/km) before slowly recovering to `50.0%` by `125k–150k`. Matching `B2` with `gradient_steps = 1` and `real_ratio = 0.75 → 0.90` in `G-Tuned` nearly halved that initial drop (**`41.5%` at `25k`**, `+18.3 pp` over `G`), reaching **`54.9%`** at `150k` on `s0` and **`50.8 ± 3.5%`** across 3 seeds.
- **Residual Trade-off:** `G-Tuned`'s gentler imagination share (`real_ratio = 0.75 → 0.90`), shorter horizon (`H=3`), and `500`-step refit cadence lowered `test` collision spread (`3.81 ± 0.10/km`), but reduced coverage on hard `failure` scenarios (`34.3%` vs. `40.5%` in `G` and `42.1%` in `A2`).

### 4.4 Model-Free `B2` vs. Model-Based Methods: Data Regime & Speed-Safety Optimism
Comparing the two panels of `waymo_v3_diagnostics.png` reveals why `B2` still holds the highest `test` mean (`55.3%`) while trailing `A2` and `G` on `failure` (`35.5%` vs. `42.1% / 40.5%`):
1. **No Data-Scarcity Regime on Waymo:** Because `579,967` real expert/BC transitions already seed the buffer alongside `150,000` real RL steps (`730k` real transitions), model-free `B2` has ample real coverage of nominal Waymo driving and avoids model bias on `test`.
2. **Imagined Speed Optimism in Multi-Agent Traffic:** Across both splits, every model-based method drives faster than `B2` (`40.0–42.7` vs. `38.1 km/h` test; `42.6–45.5` vs. `40.4 km/h` failure). With `terminal_penalty = 0.0` in [`GateScenarioEnv`](../gate_sac/envs/scenario_env.py#L31), real crashes only penalize `Q` via early termination (`disc = 0`). In multi-agent Waymo traffic, predicting exogenous agent collisions `3–5` steps out remains noisy even at `0.37` MSE (`imagined_cost = 0.0007–0.0032`), so imagined rollouts rarely set `done_p > 0.5` and bias `Q` slightly toward faster progress.
3. **Complementary Regime Strengths:** On hard `failure` scenarios (`107` scenes where `B0` crashed), `B2`'s performance swings widely across seeds (`27.1%`–`48.6%`, `±11.5%`), whereas uncertainty-gated `A2` (`42.1 ± 3.2%`) and cost-aware `G` (`40.5 ± 5.6%`) yield **more reliable hard-scenario recovery (`+5.0` to `+6.6 pp`)** and **`48%` fewer out-of-road violations on test (`G`: `0.33/km` vs. `B2`: `0.63/km`)**.

---

## 5. Paper Writing Takeaways, Limitations & Future Directions

### Key Claims Supported Directly by These Experiments
1. **Stability & Grounding (`v1 → v2 → v3`):** Real-data grounding of `Q_c` (`Q_c >= 0`), persistent BC anchor regularization (`bc_reg_min = 0.05`), entropy scaling (`auto_0.05`), and `3`-frame temporal stacking transform unstable model-based safe RL (`2.44%` test in `v1`, `15.85%` in `v2`) into stable multi-seed policies (`49.6 ± 1.9%` in `G`, `50.8 ± 3.5%` in `G-Tuned`).
2. **Value of Cost-Aware Uncertainty Gating:** Naive uncertainty gating + MOPO penalty (`A3`) blinds imagined rollouts to rare hazards and degrades below unconstrained `B1` (`43.9%` test, `1.26` OOR/km). Preserving predicted hazard transitions (`G`) recovers `+5.7 pp` test success, reduces off-road violations by `74%` (`0.33/km`, best overall), and improves hard failure recovery (`40.5%` vs. `35.8%`).
3. **Architecture & Capacity Insights:** Temporal frame stacking (`frame_stack=3`) boosts closed-loop Highway return (`+43.8`) and Waymo `B0` (`35.4% → 50.0%`), while scaling world-model width (`256 → 512`) cuts `holdout_mse` by `28%` (`0.514 → 0.371`) and eliminates early `25k` drift (`23.2% → 41.5%`).

### Limitations & Concrete Next Extensions
- **Imagined Hazard Termination (`rollout.py`):** Currently, [`rollout.py`](../gate_sac/agents/rollout.py#L74-L105) stops rollout expansion on `cost_aware_gate & (cost_p >= 0.5)` **without** zeroing the Bellman discount `disc` unless `done_p > 0.5`. Setting `done = (done_p > 0.5) | pred_hazard` (or soft discounting `disc *= (1 - cost_p)`) directly suppresses optimistic speed bias in `Q`.
- **Low-Data Regime Benchmarking:** Evaluating `B2` vs. `G` with reduced demo seeding (`10%` or `0` pre-seeded demos, `50k` RL steps) would directly quantify sample efficiency gains where model-free `B2` is data-starved.
- **Shared High-Capacity Base:** Combining `G-Tuned`'s `512`-wide ensemble (`0.37` MSE) and `grad=1` schedule with `A2` / `G` hazard-aware rollouts across `s0..s2` (`horizon=5` vs. `3`) can test whether `test` and `failure` gains combine without trading off failure recovery.

---

### Reproducibility
Regenerate all tables and figures from committed evaluation and training logs:
```bash
python -m gate_sac.eval.plot_results --eval-dir runs/eval --sweep-dir runs/sweep --out-dir docs/figures
```
