"""Run the real task of a condition for every dataset one after another and report peak memory.

Usage:  python check_task.py none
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
for dataset in range(20):
    t0 = time.time()
    result = rc.task(condition, 2.8, dataset, max_epochs=5)
    print(f"dataset {dataset:2d}: peak {peak_gb():6.2f} GB, rate {result['rate']:.2f}, fano {result['fano']:.2f}, "
          f"{time.time() - t0:.0f} s", flush=True)