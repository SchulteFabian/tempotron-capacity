"""Statistics of spike patterns given as lists (one array per pattern) of spike times and afferents.

Works for any source: Poisson or once patterns, volleys from models.sync_patterns, network output.

  spike_counts    (P, N) spike counts
  potentials      V(t) of one pattern on a time grid, for several weight vectors at once
  hill_stats      hills of V(t) for random weights: upcrossings of 0 and of +1 sd, local maxima
  rsync           synchrony index within groups and in the whole population
  pattern_summary all statistics of a set of patterns in one dict
  plot_pattern    raster plot of one pattern with V(t) below
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import fftconvolve, lfilter

import models.tempotron as tp


def spike_counts(times, affs, N):
    """(P, N) array: number of spikes of every afferent in every pattern."""
    return np.array([np.bincount(a, minlength=N) for a in affs])


def potentials(t, a, W, T, tau_m=tp.TAU_M, tau_s=tp.TAU_S, dt=0.1):
    """V(t) of one pattern on the grid 0, dt, ..., T - dt, for several weight vectors at once.

    t, a : spike times and afferents of the pattern
    W    : (R, N) weights, one row per weight vector
    Spike times are rounded down to the grid (error at most dt). Values below 1e-12 in
    magnitude (numerical noise of the FFT before the first spike) are set to 0.

    Returns (R, n_t).
    """
    n_t = int(round(T / dt))
    idx = np.minimum((np.asarray(t) / dt).astype(int), n_t - 1)
    H = np.array([np.bincount(idx, weights=w[a], minlength=n_t) for w in W])
    k = tp.kernel(np.arange(n_t) * dt, tau_m, tau_s)
    V = fftconvolve(H, k[None, :], axes=1)[:, :n_t]
    V[np.abs(V) < 1e-12] = 0.0
    return V


def random_weights(R, N, p_exc, rng):
    """(R, N) random weights: magnitude |Gaussian|, positive with probability p_exc, else negative.

    p_exc = 0.5 gives symmetric weights with mean 0 (the same distribution as a Gaussian);
    p_exc = 0.8 gives 80 % excitatory and 20 % inhibitory weights (mean about 0.48 of the sd).
    """
    sign = np.where(rng.random((R, N)) < p_exc, 1.0, -1.0)
    return sign * np.abs(rng.standard_normal((R, N)))


def count_upcrossings(V, level):
    """Upward crossings of `level` in every row of V; level is a number or one value per row."""
    level = np.asarray(level, dtype=float)
    if level.ndim:
        level = level[:, None]
    return ((V[:, :-1] < level) & (V[:, 1:] >= level)).sum(axis=1)


def count_maxima(V):
    """Number of local maxima in every row of V."""
    dV = np.diff(V, axis=1)
    return ((dV[:, :-1] > 0) & (dV[:, 1:] <= 0)).sum(axis=1)


def hill_stats(times, affs, N, T, n_weights=5, rng=None, p_exc=0.5, tau_m=tp.TAU_M, tau_s=tp.TAU_S, dt=0.1,
               max_patterns=200):
    """Mean number of hills of V(t) for random weights (see random_weights), over patterns and weights.

    Hills are counted relative to the time average of V, so that weights with a nonzero mean
    (p_exc != 0.5) are handled correctly.

    Returns dict
      up_mean : upward crossings of the mean of V (Rice: about K / 2 pi for Poisson patterns)
      up_1sd  : upward crossings of mean + 1 standard deviation (the high hills)
      maxima  : local maxima
    """
    rng = np.random.default_rng(0) if rng is None else rng
    res = []
    for t, a in list(zip(times, affs))[:max_patterns]:
        V = potentials(t, a, random_weights(n_weights, N, p_exc, rng), T, tau_m, tau_s, dt)
        m, sd = V.mean(axis=1), V.std(axis=1)
        res.append(np.stack([count_upcrossings(V, m), count_upcrossings(V, m + sd), count_maxima(V)], axis=1))
    res = np.concatenate(res)
    return dict(up_mean=res[:, 0].mean(), up_1sd=res[:, 1].mean(), maxima=res[:, 2].mean())


def rsync(times, affs, N, T, groups=None, tau=3.0, dt=0.5, max_patterns=200):
    """Synchrony index Rsync = Var_t(mean trace) / mean_i Var_t(trace_i) (Zemliak et al. 2024).

    Every spike train is filtered with an exponential kernel (time constant tau) on a grid of dt.
    groups : group of every afferent (None: blocks of 10 consecutive afferents)
    Independent spike trains give about 1/n for n neurons, perfectly synchronous ones 1.

    Returns (mean Rsync within the groups, Rsync of the whole population).
    """
    groups = np.arange(N) // 10 if groups is None else np.asarray(groups)
    labels = np.unique(groups)
    n_t = int(round(T / dt))
    decay = np.exp(-dt / tau)
    r_groups, r_pop = [], []
    with np.errstate(divide="ignore", invalid="ignore"):
        for t, a in list(zip(times, affs))[:max_patterns]:
            X = np.zeros((N, n_t))
            np.add.at(X, (a, np.minimum((np.asarray(t) / dt).astype(int), n_t - 1)), 1.0)
            X = lfilter([1.0], [1.0, -decay], X, axis=1)
            var_i = X.var(axis=1)
            r_pop.append(X.mean(axis=0).var() / var_i.mean())
            r_groups.append(np.nanmean([X[groups == g].mean(axis=0).var() / var_i[groups == g].mean()
                                        for g in labels]))
    return float(np.nanmean(r_groups)), float(np.nanmean(r_pop))


def pattern_summary(times, affs, N, T, groups=None, n_weights=5, rng=None, p_exc=0.5, max_patterns=200):
    """All statistics of a set of patterns in one dict (see the functions above)."""
    counts = spike_counts(times, affs, N)
    rs_groups, rs_pop = rsync(times, affs, N, T, groups, max_patterns=max_patterns)
    return dict(rate=counts.mean(), fano=counts.var() / counts.mean(), p_silent=(counts == 0).mean(),
                max_count=counts.max(axis=1).mean(), rsync_groups=rs_groups, rsync_pop=rs_pop,
                **hill_stats(times, affs, N, T, n_weights, rng, p_exc, max_patterns=max_patterns))


def plot_pattern(t, a, N, T, w=None, tv=None, rng=None, tau_m=tp.TAU_M, tau_s=tp.TAU_S, dt=0.1, title=""):
    """Raster plot of one pattern and, below it, V(t) for the weights w (default: random Gaussian).

    tv : volley times to mark (optional)
    """
    rng = np.random.default_rng(0) if rng is None else rng
    w = rng.standard_normal(N) if w is None else np.asarray(w)
    V = potentials(t, a, w[None, :], T, tau_m, tau_s, dt)[0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(t, a, "|", color="k", ms=3)
    ax1.set_ylabel("afferent")
    ax1.set_title(title, fontsize=9)
    ax2.plot(np.arange(V.size) * dt, V, color="C0", lw=1)
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.axhline(V.std(), color="gray", lw=0.8, ls=":")
    for v in ([] if tv is None else tv):
        ax1.axvline(v, color="C3", lw=0.8, alpha=0.4)
        ax2.axvline(v, color="C3", lw=0.8, alpha=0.4)
    ax2.set_xlabel("t (ms)")
    ax2.set_ylabel("V (random w)")
    ax2.set_xlim(0, T)
    plt.tight_layout()
    return fig