#!/bin/bash
# Extra loads for the tempotron capacity scan, one array task per (data, alpha) pair,
# so that both input types are measured at the same loads.
#
# Submit (from the project folder):  sbatch cluster/tempotron_extra.sbatch
# Merge, when all tasks are done (see the notes on part files in the message):
#   python -m experiments.tempotron_capacity --merge
#   python -m experiments.tempotron_capacity --data poisson --merge

#SBATCH --job-name=tp_extra
#SBATCH --array=0-9
#SBATCH --cpus-per-task=20          # = datasets per alpha, one core each
#SBATCH --mem-per-cpu=1500M
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%a.out

PAIRS=("poisson 3.5" "once 3.55" "once 3.45" "once 3.35" "once 3.3"
       "once 3.25" "once 3.15" "once 3.1" "poisson 2.8" "poisson 2.4")
read DATA ALPHA <<< "${PAIRS[$SLURM_ARRAY_TASK_ID]}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

module load python-3.10.2-gcc-8.5.0-f6bu3ie
source venv/bin/activate

echo "Task $SLURM_ARRAY_TASK_ID: data = $DATA, alpha = $ALPHA on $(hostname)"
python -u -m experiments.tempotron_capacity --data "$DATA" --alphas "$ALPHA" --tag "alpha${ALPHA}"