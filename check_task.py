"""Peak memory after each phase of the real task (simulation, preparation, training).

Usage:  python check_task.py <condition> <max_epochs>
"""
import resource
import sys
import time

import numpy as np
import torch

import models.tempotron as tp
from experiments import rnn_capacity as rc
from experiments import runner


def peak_gb():
    """Peak memory of this process so far in GB (macOS reports bytes, Linux kB)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


condition, max_epochs = sys.argv[1], int(sys.argv[2])
torch.set_num_threads(1)
print(f"start: {peak_gb():.2f} GB, torch threads {torch.get_num_threads()}", flush=True)

t0 = time.time()
P = runner.even_P(2.8, rc.N)
times, affs, y = rc.make_patterns(condition, P, 0)
print(f"after simulation: {peak_gb():.2f} GB ({time.time() - t0:.0f} s)", flush=True)

data = tp.prepare_spikes(times, affs, rc.N, rc.T, tp.TAU_M, tp.TAU_S)
print(f"after prepare_spikes: {peak_gb():.2f} GB", flush=True)

w0 = tp.init_weights(rc.N, np.random.default_rng([0, 1]), std=tp.W_STD)
t0 = time.time()
_, h, _ = tp.train_decay_exact(data, y, tp.THETA, lr_ini=tp.LR, mu=tp.MU, max_epochs=max_epochs,
                               rng=np.random.default_rng([0, 2]), w_init=w0, tau_decay=tp.TAU_DECAY, verbose=0)
print(f"after {len(h)} epochs of training: {peak_gb():.2f} GB ({time.time() - t0:.0f} s)", flush=True)