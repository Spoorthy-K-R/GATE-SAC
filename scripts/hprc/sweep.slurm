#!/bin/bash
#SBATCH --job-name=gatesac
#SBATCH --account=142702220759        # FASTER: 142702220759 | Grace: 132702223356
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-49
#SBATCH --time=05:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%A_%a.out

module load GCCcore/12.3.0 Python/3.11.3
source $SCRATCH/venvs/ssl/bin/activate
export MPLCONFIGDIR=$SCRATCH/tmp/mpl
mkdir -p logs $SCRATCH/tmp/mpl
cd "$SLURM_SUBMIT_DIR"

CONFIGS=(b1_sac b2_saclag b3_mbpo_h1 b3_mbpo_h3 b3_mbpo_h5 b3_mbpo_h7 a1_penalty a2_gate a3_unaware_gate g_gatesac)
N_SEEDS=5
CFG=${CONFIGS[$((SLURM_ARRAY_TASK_ID / N_SEEDS))]}
SEED=$((SLURM_ARRAY_TASK_ID % N_SEEDS))

python -m gate_sac.train \
    --config configs/$CFG.yaml \
    --splits splits/waymo.json \
    --demos runs/demos.npz \
    --bc runs/bc/actor.pt \
    --seed $SEED \
    --resume \
    --out runs/sweep/${CFG}_s${SEED}
