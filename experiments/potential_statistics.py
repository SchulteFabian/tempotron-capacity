"""What is K? Statistics of the tempotron's membrane potential for random weights.

For random weights w_i ~ N(0, 1) and random Poisson input patterns (rate 1/T per
afferent), the potential V(t) = sum_i w_i sum_s K(t - t_is) is approximately a
stationary Gaussian process. Rubin, Monasson & Sompolinsky (2010) characterise it by

    K = T / sqrt(tau_m tau_s),

the number of independent opportunities to cross the threshold. This script simulates
many such potentials (on a fine time grid, input starting BURN ms before t = 0 so
that V is stationary on [0, T)), standardises them, and measures

  - the autocorrelation C(tau), compared with the theory
    C(tau) = (tau_m e^{-tau/tau_m} - tau_s e^{-tau/tau_s}) / (tau_m - tau_s),
  - the number of upcrossings of every level u, compared with Rice's formula
    (K / 2 pi) exp(-u^2 / 2); at u = 0 these are the "periods" of the potential,
  - the time between upcrossings of 0 (the length of one period),
  - the maximum of every trace; its median is the threshold at which half of the
    random patterns would make the tempotron fire, compared with
    sqrt(2 ln(K / (2 pi ln 2))),

for the standard time constants and, to see the dependence on K, for tau_m = 40, 20,
10 and 5 ms (tau_s = tau_m / 4, i.e. K = 25, 50, 100, 200).

Results: results/potential_statistics_....npz (arrays) and ..._summary.json (numbers).

Usage (from the project folder; about a minute):

    python -m experiments.potential_statistics
"""

import numpy as np

from experiments import runner
from models import tempotron as tp

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

N, T = tp.N, tp.T
TAU_M, TAU_S = tp.TAU_M, tp.TAU_S
TAU_MS_SCAN = [40.0, 20.0, 10.0, 5.0]      # tau_m for the K dependence (tau_s = tau_m / 4)
DT = 0.1                                   # ms, time grid
BURN = 100.0                               # ms of input before t = 0 (stationarity)
N_TRACES = 2000                            # potentials per setting
LEVELS = np.round(np.arange(-1.0, 3.01, 0.25), 2)
MAX_LAG = 50.0                             # ms, autocorrelation up to this lag
N_EXAMPLES = 3                             # example traces saved for plotting
SEED = 0


def result_name():
    return runner.make_name("potential_statistics", N=N, T=T, data="poisson", tau_m=TAU_M,
                            tau_s=TAU_S, dt=DT, n=N_TRACES)


def summary_name():
    return result_name() + "_summary"


def K_of(tau_m, tau_s):
    return T / np.sqrt(tau_m * tau_s)


def autocorrelation_theory(lag, tau_m, tau_s):
    return (tau_m * np.exp(-lag / tau_m) - tau_s * np.exp(-lag / tau_s)) / (tau_m - tau_s)


def threshold_theory(K):
    """Median of the maximum of a Gaussian process with K / 2 pi expected periods."""
    return np.sqrt(2 * np.log(K / (2 * np.pi * np.log(2))))


def potentials(tau_m, tau_s, n_traces, rng):
    """n_traces standardised potentials U(t) on [0, T) for random weights and Poisson input.

    Every trace has its own weights w ~ N(0, 1) (one weight per afferent), shifted so that
    they sum to zero, and its own Poisson pattern on [-BURN, T). Without the shift, every
    trace would have a constant offset (sum of the weights) x (mean input), which only moves
    the threshold of a given tempotron and is not part of the fluctuations Rubin et al.
    describe. U is standardised with the mean and standard deviation over all traces and times.
    """
    n_t, n_burn = int(round(T / DT)), int(round(BURN / DT))
    t_k = np.arange(0, 8 * tau_m, DT)
    k = tp.kernel(t_k, tau_m, tau_s)
    nfft = 1 << int(np.ceil(np.log2(n_t + n_burn + len(k))))
    k_f = np.fft.rfft(k, nfft)
    U = np.empty((n_traces, n_t))
    for m in range(n_traces):
        w = rng.normal(0, 1, N)
        w -= w.mean()                                         # no constant offset per trace
        counts = rng.poisson((T + BURN) / T, N)               # rate 1/T on [-BURN, T)
        aff = np.repeat(np.arange(N), counts)
        idx = rng.integers(0, n_t + n_burn, aff.size)         # spike time bins
        drive = np.bincount(idx, weights=w[aff], minlength=n_t + n_burn)
        u = np.fft.irfft(np.fft.rfft(drive, nfft) * k_f, nfft)  # sum of kernels = convolution
        U[m] = u[n_burn:n_burn + n_t]
    return (U - U.mean()) / U.std()


def upcrossings(U, level):
    """Number of upcrossings of `level` in every trace."""
    return np.sum((U[:, :-1] < level) & (U[:, 1:] >= level), axis=1)


def statistics(U, tau_m, tau_s):
    """All measured quantities for one set of potentials."""
    K = K_of(tau_m, tau_s)
    n_lag = int(round(MAX_LAG / DT))
    lags = np.arange(0, n_lag + 1, 10) * DT                       # every 1 ms
    C = np.array([np.mean(U[:, :U.shape[1] - int(round(l / DT))] * U[:, int(round(l / DT)):])
                  for l in lags])
    n_up = np.array([upcrossings(U, u).mean() for u in LEVELS])
    n0 = upcrossings(U, 0.0)
    gaps = []
    for u in U:
        t_up = np.flatnonzero((u[:-1] < 0) & (u[1:] >= 0)) * DT
        gaps.extend(np.diff(t_up))
    vmax = U.max(axis=1)
    return dict(K=K, lags=lags, C=C, C_theory=autocorrelation_theory(lags, tau_m, tau_s),
                n_up=n_up, n_up_rice=K / (2 * np.pi) * np.exp(-LEVELS ** 2 / 2),
                n0=n0, gaps=np.array(gaps), vmax=vmax)


def compute():
    rng = np.random.default_rng(SEED)
    U = potentials(TAU_M, TAU_S, N_TRACES, rng)
    st = statistics(U, TAU_M, TAU_S)
    arrays = dict(levels=LEVELS, lags=st["lags"], C=st["C"], C_theory=st["C_theory"],
                  n_up=st["n_up"], n_up_rice=st["n_up_rice"], n0=st["n0"], gaps=st["gaps"],
                  vmax=st["vmax"], examples=U[:N_EXAMPLES], t=np.arange(U.shape[1]) * DT)

    # K dependence: periods and median maximum for several tau_m
    scan = []
    for tau_m in TAU_MS_SCAN:
        U_k = potentials(tau_m, tau_m / 4, N_TRACES, rng)
        K = K_of(tau_m, tau_m / 4)
        scan.append(dict(tau_m=tau_m, K=K, periods=float(upcrossings(U_k, 0.0).mean()),
                         periods_rice=float(K / (2 * np.pi)),
                         median_max=float(np.median(U_k.max(axis=1))),
                         median_max_theory=float(threshold_theory(K))))
    arrays["scan_K"] = np.array([s["K"] for s in scan])
    arrays["scan_periods"] = np.array([s["periods"] for s in scan])
    arrays["scan_median_max"] = np.array([s["median_max"] for s in scan])

    K = st["K"]
    summary = dict(
        K=float(K), periods=float(st["n0"].mean()), periods_std=float(st["n0"].std()),
        periods_rice=float(K / (2 * np.pi)),
        period_mean=float(st["gaps"].mean()), period_median=float(np.median(st["gaps"])),
        period_theory=float(2 * np.pi * np.sqrt(TAU_M * TAU_S)),
        median_max=float(np.median(st["vmax"])), median_max_theory=float(threshold_theory(K)),
        scan=scan,
    )
    return arrays, summary


def load():
    """Arrays and summary numbers, as one dict (summary under the key "summary")."""
    res = runner.load_results(result_name(), "potential_statistics", kind="npz")
    res["summary"] = runner.load_results(summary_name(), "potential_statistics", kind="json")
    return res


def main():
    arrays, summary = compute()
    runner.save_arrays(arrays, result_name())
    runner.save_json(summary, summary_name())
    s = summary
    print(f"K = {s['K']:.0f}: upcrossings of 0 per trace {s['periods']:.2f} ± {s['periods_std']:.2f} "
          f"(Rice: K/2pi = {s['periods_rice']:.2f})")
    print(f"Period: mean {s['period_mean']:.1f} ms, median {s['period_median']:.1f} ms "
          f"(2 pi sqrt(tau_m tau_s) = {s['period_theory']:.1f} ms)")
    print(f"Median of the maximum: {s['median_max']:.2f} (theory {s['median_max_theory']:.2f})")
    for row in s["scan"]:
        print(f"tau_m = {row['tau_m']:4g} ms, K = {row['K']:5.0f}: periods {row['periods']:6.2f} "
              f"(Rice {row['periods_rice']:6.2f}), median max {row['median_max']:.2f} "
              f"(theory {row['median_max_theory']:.2f})")


if __name__ == "__main__":
    main()