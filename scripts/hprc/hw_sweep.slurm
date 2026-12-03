#!/bin/bash
#SBATCH --job-name=gatesac_hw
#SBATCH --account=142702220759        # FASTER: 142702220759 | Grace: 132702223356
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/%x_%A_%a.out

module load GCCcore/12.3.0 Python/3.11.3
source $SCRATCH/venvs/ssl/bin/activate
export MPLCONFIGDIR=$SCRATCH/tmp/mpl
mkdir -p logs runs/hw $SCRATCH/tmp/mpl
cd "$SLURM_SUBMIT_DIR"

NAMES=(B2 G_mlp G_others G_stack3 G_gru G_gru_others)
CFGS=(configs/b2_saclag.yaml configs/g_gatesac.yaml configs/g_gatesac_others.yaml configs/g_gatesac_stack3.yaml configs/g_gatesac_gru.yaml configs/g_gatesac_gru_others.yaml)
DEMOS=(runs/hw/demos_base.npz runs/hw/demos_base.npz runs/hw/demos_others.npz runs/hw/demos_stack3.npz runs/hw/demos_stack3.npz runs/hw/demos_gru_others.npz)
BCS=(runs/hw/bc_base.pt runs/hw/bc_base.pt runs/hw/bc_others.pt runs/hw/bc_stack3.pt runs/hw/bc_gru.pt runs/hw/bc_gru_others.pt)

i=$SLURM_ARRAY_TASK_ID
NAME=${NAMES[$i]}
CFG=${CFGS[$i]}

python -m gate_sac.train \
    --config $CFG \
    --splits runs/hw/splits_highway.json \
    --demos ${DEMOS[$i]} \
    --bc ${BCS[$i]} \
    --total-steps 50000 \
    --seed 0 \
    --resume \
    --out runs/hw/${NAME}_s0

python -m gate_sac.eval.evaluate \
    --splits runs/hw/splits_highway.json \
    --split test \
    --model runs/hw/${NAME}_s0/model_final.zip \
    --out runs/hw/eval_${NAME}.json
