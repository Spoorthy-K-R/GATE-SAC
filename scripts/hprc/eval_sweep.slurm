#!/bin/bash
#SBATCH --job-name=gatesac_eval
#SBATCH --account=142702220759
#SBATCH --array=0-49
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x_%A_%a.out

module load GCCcore/12.3.0 Python/3.11.3
source $SCRATCH/venvs/ssl/bin/activate
export MPLCONFIGDIR=$SCRATCH/tmp/mpl
mkdir -p logs runs/eval $SCRATCH/tmp/mpl
cd "$SLURM_SUBMIT_DIR"

CONFIGS=(b1_sac b2_saclag b3_mbpo_h1 b3_mbpo_h3 b3_mbpo_h5 b3_mbpo_h7 a1_penalty a2_gate a3_unaware_gate g_gatesac)
N_SEEDS=5
CFG=${CONFIGS[$((SLURM_ARRAY_TASK_ID / N_SEEDS))]}
SEED=$((SLURM_ARRAY_TASK_ID % N_SEEDS))
RUN_DIR="runs/sweep/${CFG}_s${SEED}"

if [ ! -f "${RUN_DIR}/model_final.zip" ]; then
    echo "ERROR: ${RUN_DIR}/model_final.zip missing (training incomplete); refusing silent partial fallback." >&2
    exit 1
fi

# 1. Evaluate on held-out TEST split
python -m gate_sac.eval.evaluate \
    --splits splits/waymo.json \
    --split test \
    --model "${RUN_DIR}/model_final.zip" \
    --out "runs/eval/${CFG}_s${SEED}_test.json"

# 2. Evaluate on mined BC-FAILURE split
python -m gate_sac.eval.evaluate \
    --splits splits/waymo.json \
    --split failure \
    --model "${RUN_DIR}/model_final.zip" \
    --out "runs/eval/${CFG}_s${SEED}_failure.json"
