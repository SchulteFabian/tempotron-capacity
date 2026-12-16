"""Current memory during the network simulation, every 500 time steps.

Usage:  python sim_probe.py <variant>     variant: full, noevents or norandn
"""
import sys
import time

import torch

import models.rnn as rnn
from experiments import rnn_capacity as rc
from experiments import runner


def current_gb():
    """Memory the process holds right now in GB (Linux only: /proc/self/statm, in pages of 4 kB)."""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096 / 1e9


variant = sys.argv[1]
torch.set_num_threads(1)
P, N = runner.even_P(2.8, rc.N), rc.N
X = torch.bernoulli(torch.full((P, N), 0.5), generator=torch.Generator().manual_seed(0))
drive = rnn.NoisyCurrent(X, torch.Generator().manual_seed(2), I0=0.468)
noise_bank = [drive.noise_amp * torch.randn((P, N), generator=drive.gen) for _ in range(10)]

n_steps, n_burn = int(round(rnn.T / rnn.DT)), int(round(rnn.BURN / rnn.DT))
V, ref = torch.zeros(P, N), torch.zeros(P, N)
ev_k, ev_p, ev_n = [], [], []
t0 = time.time()
print(f"{variant}: start {current_gb():.2f} GB", flush=True)
with torch.no_grad():
    for k in range(-n_burn, n_steps):
        if variant == "norandn":
            I_ext = drive.I + noise_bank[k % 10]
        else:
            I_ext = drive.step()
        V = V + rnn.DT / rnn.TAU_M * (-V + I_ext)
        V = torch.where(ref > 0, torch.zeros_like(V), V)
        ref = ref - rnn.DT
        spiked = V >= rnn.THETA
        if spiked.any():
            if k >= 0 and variant != "noevents":
                p_idx, n_idx = spiked.nonzero(as_tuple=True)
                ev_k.append(torch.full((len(p_idx),), k))
                ev_p.append(p_idx.clone())
                ev_n.append(n_idx.clone())
            V = torch.where(spiked, torch.zeros_like(V), V)
            ref = torch.where(spiked, torch.full_like(ref, rnn.T_REF), ref)
        if (k + n_burn) % 500 == 0:
            print(f"step {k + n_burn:5d}: {current_gb():6.2f} GB  ({time.time() - t0:.0f} s)", flush=True)
print(f"end: {current_gb():.2f} GB, {sum(len(e) for e in ev_p)} spikes recorded", flush=True)