#!/bin/bash
# Tempotron capacity on Gaussian gamma-train patterns: one array task per (condition, alpha).
# 156 tasks (13 conditions x 12 alphas), each runs the 20 datasets of its job in parallel.
# The job list:  python -m experiments.rate_capacity --list-jobs
#
# Submit:   from the project folder:  mkdir -p logs && sbatch cluster/rate_capacity.sbatch
# Status:   squeue -u $USER
# Restart:  just sbatch again - finished datasets are skipped.
# Merge:    when all tasks are done:  python -m experiments.rate_capacity --merge

#SBATCH --job-name=tp_rate
#SBATCH --array=0-155
#SBATCH --cpus-per-task=20          # = datasets per job, one core each
#SBATCH --mem-per-cpu=2000M
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%a.out

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
module load python-3.10.2-gcc-8.5.0-f6bu3ie
source venv/bin/activate

echo "Task $SLURM_ARRAY_TASK_ID on $(hostname)"
python -u -m experiments.rate_capacity --job "$SLURM_ARRAY_TASK_ID"