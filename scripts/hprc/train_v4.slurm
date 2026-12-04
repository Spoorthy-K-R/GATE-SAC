#!/bin/bash
#SBATCH --job-name=gatesac_v4
#SBATCH --account=142702220759        # FASTER: 142702220759
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --time=05:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%A_%a.out

module load GCCcore/12.3.0 Python/3.11.3
source $SCRATCH/venvs/ssl/bin/activate
export MPLCONFIGDIR=$SCRATCH/tmp/mpl
mkdir -p logs runs/eval $SCRATCH/tmp/mpl
cd "$SLURM_SUBMIT_DIR"

SEED=$SLURM_ARRAY_TASK_ID
OUT_DIR="runs/sweep/g_v4_s${SEED}"

python -m gate_sac.train \
    --config configs/g_v4.yaml \
    --splits splits/waymo.json \
    --demos runs/demos.npz \
    --bc runs/bc/actor.pt \
    --seed $SEED \
    --resume \
    --out "$OUT_DIR"

python -m gate_sac.eval.evaluate \
    --splits splits/waymo.json \
    --split test \
    --model "${OUT_DIR}/model_final.zip" \
    --out "runs/eval/g_v4_s${SEED}_test.json"

python -m gate_sac.eval.evaluate \
    --splits splits/waymo.json \
    --split failure \
    --model "${OUT_DIR}/model_final.zip" \
    --out "runs/eval/g_v4_s${SEED}_failure.json"
