"""Spike patterns with adjustable synchrony: volleys of near-simultaneous spikes plus background spikes.

Every pattern contains n_volleys volleys. A fraction f_sync of all spikes lies in volleys (with
Gaussian jitter around the volley time), the rest is background, uniform in [0, T). On average
every afferent fires one spike per pattern. Nothing depends on the label.

Options
-------
count   = "once":    every afferent fires exactly one spike (in a volley with probability f_sync)
          "poisson": Poisson spike counts with mean 1 (background mean 1 - f_sync, volleys f_sync)
members = "random":  every volley recruits afferents from the whole population, new in every pattern
          "groups":  the afferents are split into n_groups fixed groups (afferent i belongs to group
                     i * n_groups // N); every volley belongs to one group and recruits only from it
timing  = "uniform": volley times independent and uniform in [0, T)
          "spaced":  one volley in the middle half of each slot of length T / n_volleys, so that
                     neighbouring volleys are at least T / (2 n_volleys) apart

Output format as models.tempotron.make_dataset_poisson: lists (one array per pattern) of spike
times and afferents, and balanced labels y.
"""

import numpy as np


def volley_times(n_volleys, T, rng, timing="uniform"):
    """Sorted times of the n_volleys volleys of one pattern (see timing in the module docstring)."""
    if timing == "uniform":
        return np.sort(rng.uniform(0, T, n_volleys))
    if timing == "spaced":
        slot = T / n_volleys
        return (np.arange(n_volleys) + 0.25 + 0.5 * rng.random(n_volleys)) * slot
    raise ValueError(f"Unknown timing {timing}")


def jittered(t0, jitter, T, rng):
    """t0 plus Gaussian jitter with standard deviation `jitter`; values outside [0, T) are drawn again."""
    t0 = np.asarray(t0, dtype=float)
    t = t0 + jitter * rng.standard_normal(t0.size)
    bad = (t < 0) | (t >= T)
    while bad.any():
        t[bad] = t0[bad] + jitter * rng.standard_normal(bad.sum())
        bad = (t < 0) | (t >= T)
    return t


def group_of(N, n_groups):
    """Fixed group of every afferent: afferent i belongs to group i * n_groups // N."""
    return np.arange(N) * n_groups // N


def make_pattern_sync(N, T, rng, n_volleys, f_sync, jitter=0.0, count="once",
                      members="random", n_groups=None, timing="uniform"):
    """One pattern with volleys (see the module docstring for the options).

    Returns
    -------
    times : spike times (unsorted)
    affs  : afferent of each spike
    tv    : volley times
    """
    if not 0 <= f_sync <= 1:
        raise ValueError("f_sync must lie in [0, 1]")
    if n_volleys < 1:
        raise ValueError("n_volleys must be at least 1")
    tv = volley_times(n_volleys, T, rng, timing)

    # which volleys may an afferent join: all (random) or those of its own group (groups)
    if members == "random":
        eligible = np.ones((N, n_volleys), dtype=bool)
    elif members == "groups":
        if n_groups is None:
            raise ValueError("members='groups' needs n_groups")
        vgroup = rng.permutation(np.arange(n_volleys) % n_groups)     # volleys spread evenly over groups
        eligible = group_of(N, n_groups)[:, None] == vgroup[None, :]
    else:
        raise ValueError(f"Unknown members {members}")
    n_elig = eligible.sum(axis=1)                                     # eligible volleys per afferent

    if count == "once":
        # each afferent: one spike, in a volley with probability f_sync (if it has an eligible volley)
        in_volley = (rng.random(N) < f_sync) & (n_elig > 0)
        affs = np.arange(N)
        times = rng.uniform(0, T, N)                                  # background times for everyone
        for i in np.flatnonzero(in_volley):                           # replaced for the volley afferents
            v = rng.choice(np.flatnonzero(eligible[i]))
            times[i] = jittered([tv[v]], jitter, T, rng)[0]
    elif count == "poisson":
        # each afferent joins each eligible volley with probability f_sync / n_elig (mean f_sync volley
        # spikes) and fires Poisson(1 - f_sync) background spikes; without eligible volley Poisson(1)
        q = np.where(n_elig > 0, f_sync / np.maximum(n_elig, 1), 0.0)
        joined = eligible & (rng.random((N, n_volleys)) < q[:, None])
        a_v, v_idx = np.nonzero(joined)
        t_v = jittered(tv[v_idx], jitter, T, rng)
        n_bg = rng.poisson(np.where(n_elig > 0, 1 - f_sync, 1.0))
        a_bg = np.repeat(np.arange(N), n_bg)
        t_bg = rng.uniform(0, T, a_bg.size)
        affs = np.concatenate([a_v, a_bg])
        times = np.concatenate([t_v, t_bg])
    else:
        raise ValueError(f"Unknown count {count}")
    return times, affs.astype(int), tv


def make_dataset_sync(N, P, T, rng, **options):
    """P patterns with volleys and balanced labels, in the format of make_dataset_poisson.

    options : n_volleys, f_sync and optionally jitter, count, members, n_groups, timing
              (see make_pattern_sync)
    """
    times, affs = [], []
    for _ in range(P):
        t, a, _ = make_pattern_sync(N, T, rng, **options)
        times.append(t)
        affs.append(a)
    y = rng.permutation(np.repeat([0, 1], P // 2))
    return times, affs, y