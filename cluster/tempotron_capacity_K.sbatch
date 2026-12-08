#!/bin/bash
# Tempotron capacity vs K (once and poisson data): one array task per (data, K, alpha).
# 70 tasks (2 data types x 5 K x 7 alphas), each runs the 20 datasets of its job in parallel.
# The job list:  python -m experiments.tempotron_capacity_K --list-jobs
#
# Setup:    project folder on the cluster (git clone / git pull), venv with cluster/requirements.txt
# Submit:   from the project folder:  mkdir -p logs && sbatch cluster/tempotron_capacity_K.sbatch
# Status:   squeue -u $USER
# Restart:  just sbatch again - finished datasets are skipped.
# Merge:    when all tasks are done:
#               python -m experiments.tempotron_capacity_K --data once --merge
#               python -m experiments.tempotron_capacity_K --data poisson --merge

#SBATCH --job-name=tp_K
#SBATCH --array=0-69
#SBATCH --cpus-per-task=20          # = datasets per job, one core each
#SBATCH --mem-per-cpu=1500M
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%a.out

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

module load python-3.10.2-gcc-8.5.0-f6bu3ie
source venv/bin/activate

echo "Task $SLURM_ARRAY_TASK_ID on $(hostname)"
python -u -m experiments.tempotron_capacity_K --round "${1:-1}" --job "$SLURM_ARRAY_TASK_ID"