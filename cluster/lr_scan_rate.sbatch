#!/bin/bash
# Learning-rate checks for gamma spike patterns at N = 200: one array task per setting.
# Every task runs 60 trainings (2 alphas x 5 lr factors x 6 datasets) on 20 cores.
#
# Submit:   from the project folder:  mkdir -p logs && sbatch cluster/lr_scan_rate.sbatch
# Result:   printed at the end of logs/tp_lr_<task>.out, and in results/ (lr_scan_rate_...)

#SBATCH --job-name=tp_lr
#SBATCH --array=0-5
#SBATCH --cpus-per-task=20
#SBATCH --mem-per-cpu=2000M
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%a.out

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
module load python-3.10.2-gcc-8.5.0-f6bu3ie
source venv/bin/activate

SETTINGS=("--rate 10 --k 1"
          "--rate 10 --k 20"
          "--rate 20 --k 1"
          "--rate 20 --k 20"
          "--rate 10 --k 1 --K 25"
          "--rate 10 --k 1 --K 400")

echo "Task $SLURM_ARRAY_TASK_ID on $(hostname): ${SETTINGS[$SLURM_ARRAY_TASK_ID]}"
python -u -m experiments.lr_scan_rate --N 200 ${SETTINGS[$SLURM_ARRAY_TASK_ID]} --n-jobs 20