"""Peak memory of pattern generation and prepare_spikes for one condition.

Run from the project folder:  python measure_memory.py poisson   (and then: none)
"""
import resource
import sys

import numpy as np

import models.tempotron as tp
from experiments import rnn_capacity as rc
from experiments import runner


def peak_gb():
    """Peak memory of this process so far in GB (macOS reports bytes, Linux kB)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def nbytes(obj):
    """Total size of all numpy arrays in obj (an array, a list of arrays, or an object holding them)."""
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, (list, tuple)):
        return sum(nbytes(o) for o in obj)
    if hasattr(obj, "__dict__"):
        return sum(nbytes(v) for v in vars(obj).values())
    return 0


condition = sys.argv[1]
P = runner.even_P(2.8, rc.N)
print(f"{condition}: P = {P}, start {peak_gb():.2f} GB")

times, affs, y = rc.make_patterns(condition, P, 0)
n_spikes = np.array([len(t) for t in times])
print(f"after patterns: {peak_gb():.2f} GB, spikes per pattern: mean {n_spikes.mean():.0f}, max {n_spikes.max()}")
print(f"unique spike times per pattern (mean): {np.mean([len(np.unique(t)) for t in times]):.0f}")

data = tp.prepare_spikes(times, affs, rc.N, rc.T, tp.TAU_M, tp.TAU_S)
print(f"after prepare_spikes: {peak_gb():.2f} GB, arrays in ExactData: {nbytes(data) / 1e9:.2f} GB")
for name, value in vars(data).items():
    size = nbytes(value)
    if size > 1e7:
        print(f"   {name}: {size / 1e9:.2f} GB")