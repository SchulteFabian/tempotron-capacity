#!/bin/bash
# Tempotron capacity on spike patterns of a recurrent network: one array task per (condition, alpha).
# 153 tasks (17 conditions x 9 alphas), each runs the 20 datasets of its job in parallel.
# The job list:  python -m experiments.rnn_capacity --list-jobs
#
# Setup:    project folder on the cluster (git pull), venv with cluster/requirements.txt (needs torch:
#           pip install -r cluster/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu)
# Submit:   from the project folder:  mkdir -p logs && sbatch cluster/rnn_capacity.sbatch
# Status:   squeue -u $USER
# Restart:  just sbatch again - finished datasets are skipped.
# Merge:    when all tasks are done:  python -m experiments.rnn_capacity --merge

#SBATCH --job-name=tp_rnn
#SBATCH --array=0-152
#SBATCH --cpus-per-task=20          # = datasets per job, one core each
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%a.out

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

module load python-3.10.2-gcc-8.5.0-f6bu3ie
source venv/bin/activate

echo "Task $SLURM_ARRAY_TASK_ID on $(hostname)"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
python -u -m experiments.rnn_capacity --job "$SLURM_ARRAY_TASK_ID"