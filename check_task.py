"""Run the real task of a condition for several datasets one after another and report peak memory.

Usage:  python check_task.py <condition> <n_datasets> <max_epochs>
        e.g. python check_task.py none 1 500
"""
import resource
import sys
import time

from experiments import rnn_capacity as rc


def peak_gb():
    """Peak memory of this process so far in GB (macOS reports bytes, Linux kB)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


condition = sys.argv[1]
n_datasets = int(sys.argv[2])
max_epochs = int(sys.argv[3])
for dataset in range(n_datasets):
    t0 = time.time()
    result = rc.task(condition, 2.8, dataset, max_epochs=max_epochs)
    print(f"dataset {dataset:2d}: peak {peak_gb():6.2f} GB, epochs {result['epochs']}, "
          f"min errors {result['min_errors']}, {time.time() - t0:.0f} s", flush=True)