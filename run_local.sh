#!/usr/bin/env bash
# GATE-SAC Local Executable Runner (No HPRC Required)
#
# Usage:
#   ./run_local.sh eval [data_dir]  # Evaluate pre-trained B0, B2, A3, G checkpoints (default: bundled Waymo)
#   ./run_local.sh demo             # Full end-to-end local pipeline smoke test on bundled nuScenes scenarios
#   ./run_local.sh plots            # Regenerate evaluation & training figures from committed runs/

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON="$(command -v python || command -v python3)"
  fi
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/gatesac_mpl}"
MODE="${1:-eval}"

case "$MODE" in
  eval)
    DATA_DIR="${2:-waymo}"
    SPLIT_OUT="runs/local_demo/eval_splits.json"
    mkdir -p runs/local_demo
    echo "=== [GATE-SAC] Evaluating pre-trained policies on '$DATA_DIR' ==="
    if [[ "$DATA_DIR" == "waymo" ]]; then
      cat > "$SPLIT_OUT" <<'JSON'
{"data_dir": "waymo", "n_total": 3, "dropped": [], "train": [0, 1, 2], "test": [0, 1, 2], "failure": []}
JSON
    else
      "$PYTHON" -m gate_sac.data.splits --data "$DATA_DIR" --out "$SPLIT_OUT" --test-frac 0.2
    fi

    echo "--- B0: Behavior Cloning ---"
    "$PYTHON" -m gate_sac.eval.evaluate --splits "$SPLIT_OUT" --split test --config configs/g_gatesac.yaml --bc runs/bc/actor.pt

    for pair in \
      "B2 (SAC-Lagrangian):runs/sweep/b2_saclag_s0/model_final.zip" \
      "A3 (Cost-Unaware Gate):runs/sweep/a3_unaware_gate_s0/model_final.zip" \
      "G (GATE-SAC):runs/sweep/g_gatesac_s0/model_final.zip"; do
      LABEL="${pair%%:*}"
      CKPT="${pair#*:}"
      if [[ -f "$CKPT" ]]; then
        echo "--- $LABEL ---"
        "$PYTHON" -m gate_sac.eval.evaluate --splits "$SPLIT_OUT" --split test --model "$CKPT"
      fi
    done
    ;;

  demo)
    OUT="runs/local_demo"
    mkdir -p "$OUT"
    SPLIT="$OUT/nuscenes_demo.json"
    CFG="$OUT/local_gatesac.yaml"

    cat > "$CFG" <<'YAML'
base: ../../configs/g_gatesac.yaml
sac:
  buffer_size: 50000
  batch_size: 64
  gradient_steps: 1
agent:
  warmup_updates: 100
  critic_pretrain_updates: 50
  bc_reg_anneal_updates: 400
  model_train_freq: 250
  model_init_updates: 200
  model_max_updates: 100
  rollout:
    batch_size: 256
    horizon: 5
    gate: true
    cost_aware_gate: true
    penalty: 0.05
train:
  total_steps: 500
  checkpoint_every: 500
  log_interval: 5
YAML

    echo "=== [1/6] Building splits on MetaDrive bundled nuScenes scenarios ==="
    "$PYTHON" -m gate_sac.data.splits --data nuscenes --out "$SPLIT" --test-frac 0.25 --min-ego-distance 20.0

    echo "=== [2/6] Collecting 3-frame DART expert demonstrations ==="
    "$PYTHON" -m gate_sac.bc.collect --splits "$SPLIT" --split train --config "$CFG" \
      --episodes-per-scenario 2 --noise-std 0.1 --out "$OUT/demos.npz"

    echo "=== [3/6] Training Behavior Cloning baseline (B0) ==="
    "$PYTHON" -m gate_sac.bc.train_bc --demos "$OUT/demos.npz" --config "$CFG" \
      --epochs 10 --seed 0 --out "$OUT/bc/actor.pt"

    echo "=== [4/6] Mining BC failure scenarios ==="
    "$PYTHON" -m gate_sac.bc.mine_failures --splits "$SPLIT" --config "$CFG" \
      --bc "$OUT/bc/actor.pt" --min-route-completion 0.8

    echo "=== [5/6] Running GATE-SAC fine-tuning (500 env steps local demo) ==="
    "$PYTHON" -m gate_sac.train --config "$CFG" --splits "$SPLIT" \
      --demos "$OUT/demos.npz" --bc "$OUT/bc/actor.pt" --seed 0 --out "$OUT/g_demo"

    echo "=== [6/6] Evaluating trained B0 vs. GATE-SAC on test split ==="
    echo "--- B0 (BC) ---"
    "$PYTHON" -m gate_sac.eval.evaluate --splits "$SPLIT" --split test --config "$CFG" \
      --bc "$OUT/bc/actor.pt" --out "$OUT/eval_b0.json"
    echo "--- GATE-SAC ---"
    "$PYTHON" -m gate_sac.eval.evaluate --splits "$SPLIT" --split test --model "$OUT/g_demo/model_final.zip" \
      --out "$OUT/eval_g.json"
    echo "Done! Local demo artifacts saved under $OUT/"
    ;;

  plots)
    echo "=== [GATE-SAC] Regenerating Waymo v3 evaluation & diagnostic figures ==="
    "$PYTHON" -m gate_sac.eval.plot_results --eval-dir runs/eval --sweep-dir runs/sweep --out-dir docs/figures
    echo "Figures updated in docs/figures/"
    ;;

  *)
    echo "Usage: ./run_local.sh {eval [data_dir] | demo | plots}"
    exit 1
    ;;
esac
