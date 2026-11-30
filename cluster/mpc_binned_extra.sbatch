#!/bin/bash
# Extra (bins, alpha) points of the binned multi-perceptron scan, one array task per pair.
# The first argument chooses the learning rate schedule and the list of pairs:
#
#   decay     decaying lr (2000 epochs): bins 5, 6, 8, 10, 12 at alpha 2.6 ... 3.2,
#             and bins 50, 60 at alpha 2.2, 2.4, 2.6          -> 41 tasks
#   constant  constant lr: bins 2, 3, 4 at alpha 2.0 ... 3.0   -> 18 tasks
#
# Submit (from the project folder; --array must match the number of tasks):
#   sbatch --array=0-40 cluster/mpc_binned_extra.sbatch decay
#   sbatch --array=0-17 cluster/mpc_binned_extra.sbatch constant
# Merge:
#   python -m experiments.mpc_binned_scan --tau-decay 2000 --merge     # decay
#   python -m experiments.mpc_binned_scan --merge                      # constant

#SBATCH --job-name=mpc_extra
#SBATCH --cpus-per-task=20          # = datasets per (bins, alpha), one core each
#SBATCH --mem-per-cpu=1500M
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out

MODE=$1
PAIRS=()
if [ "$MODE" = "decay" ]; then
    for B in 12 10 8 6 5; do for A in 3.2 3.1 3.0 2.9 2.8 2.7 2.6; do PAIRS+=("$B $A"); done; done
    for B in 60 50; do for A in 2.6 2.4 2.2; do PAIRS+=("$B $A"); done; done
    EXTRA="--tau-decay 2000"
elif [ "$MODE" = "constant" ]; then
    for B in 4 3 2; do for A in 3.0 2.8 2.6 2.4 2.2 2.0; do PAIRS+=("$B $A"); done; done
    EXTRA=""
else
    echo "First argument must be 'decay' or 'constant'"; exit 1
fi

if [ "$SLURM_ARRAY_TASK_ID" -ge "${#PAIRS[@]}" ]; then
    echo "Task $SLURM_ARRAY_TASK_ID: only ${#PAIRS[@]} pairs, nothing to do"; exit 0
fi
read B ALPHA <<< "${PAIRS[$SLURM_ARRAY_TASK_ID]}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

module load python-3.10.2-gcc-8.5.0-f6bu3ie
source venv/bin/activate

echo "Task $SLURM_ARRAY_TASK_ID ($MODE): bins = $B, alpha = $ALPHA on $(hostname)"
python -u -m experiments.mpc_binned_scan --data poisson --bins "$B" --alphas "$ALPHA" $EXTRA \
    --tag "B${B}_alpha${ALPHA}"