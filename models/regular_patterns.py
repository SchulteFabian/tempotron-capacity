"""Spike patterns with regular spike trains (gamma renewal processes) and their controls.

Every afferent fires a stationary gamma renewal process with `rate` spikes per pattern on average:
the intervals between its spikes are independent gamma-distributed numbers with shape k and
mean T / rate (relative spread 1 / sqrt(k)). k = 1 gives Poisson trains, large k nearly periodic
ones (with a random phase per afferent and pattern).

shuffle=True gives the control: every afferent keeps the number of spikes it has in the regular
pattern, but its spike times are drawn uniformly in [0, T) (same counts, no temporal regularity).

Output format as models.tempotron.make_dataset_poisson: lists (one array per pattern) of spike
times and afferents, and balanced labels y.
"""

import numpy as np


def gamma_trains(N, T, rate, k, rng, burn=5):
    """Spike times and afferents of N independent stationary gamma trains on [0, T).

    The trains start `burn` mean intervals before 0, so that they are stationary at t = 0.
    """
    isi_mean = T / rate
    t0 = -burn * isi_mean
    n = int(np.ceil(1.5 * (rate + burn) + 10))                  # intervals per train, extended if needed
    t = t0 + np.cumsum(rng.gamma(k, isi_mean / k, (N, n)), axis=1)
    while (t[:, -1] < T).any():                                 # rare: a train has not reached T yet
        more = t[:, -1:] + np.cumsum(rng.gamma(k, isi_mean / k, (N, n)), axis=1)
        t = np.concatenate([t, more], axis=1)
    keep = (t >= 0) & (t < T)
    affs = np.broadcast_to(np.arange(N)[:, None], t.shape)[keep]
    return t[keep], affs.astype(int)


def make_pattern_regular(N, T, rng, rate, k, shuffle=False):
    """One pattern of gamma trains; shuffle=True: same spike counts per afferent, uniform times."""
    times, affs = gamma_trains(N, T, rate, k, rng)
    if shuffle:
        times = rng.uniform(0, T, times.size)
    return times, affs


def make_dataset_regular(N, P, T, rng, rate, k, shuffle=False):
    """P patterns and balanced labels, in the format of make_dataset_poisson."""
    times, affs = [], []
    for _ in range(P):
        t, a = make_pattern_regular(N, T, rng, rate, k, shuffle)
        times.append(t)
        affs.append(a)
    y = rng.permutation(np.repeat([0, 1], P // 2))
    return times, affs, y