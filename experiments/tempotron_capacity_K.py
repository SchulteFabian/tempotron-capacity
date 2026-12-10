"""Tempotron capacity as a function of K = T / sqrt(tau_m tau_s).

K is varied through the time constants: tau_m = 2 T / K and tau_s = tau_m / 4 (the ratio
tau_m / tau_s = 4 is fixed, so the kernel only changes its time scale). T, N and all other
settings are those of experiments/tempotron_capacity.py, except the learning rate.

Learning rate: after an error the rule changes V(t_max) by lr * sum_i kernel(t_max - t_i)^2,
and this sum grows in proportion to tau_m (more spikes within the kernel). With a fixed lr
the effective step size would therefore be 4 times too large at K = 25 and 4 times too small
at K = 400 (tested: at K = 25 near-misses converge with lr / 4, at K = 400 the residual errors
drop from ~600 to ~30 with 4 lr). So lr = LR * K / 100, the standard value at K = 100.

With the same seeds ([s, 0] data, [s, 1] initial weights, [s, 2] pattern order), dataset s
at load alpha has the same spike patterns for every K: only the time constants differ.

Both data types (once, poisson) are scanned; each has its own result file. The loads
are the same wide grid for every K (ALPHAS), since the K dependence is not known in advance.

Result: one row per (K, alpha, dataset) with tau_m, lr, epochs, converged, min_errors.

Usage (from the project folder):

    python -m experiments.tempotron_capacity_K --list-jobs           # the cluster jobs
    python -m experiments.tempotron_capacity_K --job 3               # one job (data, K, alpha)
    python -m experiments.tempotron_capacity_K --data poisson --Ks 25 --alphas 2.7 --n-jobs 7

On the cluster: cluster/tempotron_capacity_K.sbatch (one array task per job), then
    python -m experiments.tempotron_capacity_K --data once --merge
    python -m experiments.tempotron_capacity_K --data poisson --merge
"""

from functools import partial

import numpy as np

from experiments import runner
from models import tempotron as tp

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

N, T, THETA, W_STD = tp.N, tp.T, tp.THETA, tp.W_STD
TAU_RATIO = 4                                   # tau_m / tau_s, fixed
LR, MU, TAU_DECAY = tp.LR, tp.MU, tp.TAU_DECAY  # LR: standard value, used at K = 100
LR_SCALING = True                               # lr = LR * K / 100 (False: LR for every K)
DATA_TYPES = ["once", "poisson"]
KS = [25, 50, 100, 200, 400]                    # tau_m = 40, 20, 10, 5, 2.5 ms
ALPHAS = {"once": [2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2],
          "poisson": [2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0]}
N_DATASETS = 20
MAX_EPOCHS = 20000

# Round 2: loads added after the first scan, where needed: {(data, K): [alphas]}
ALPHAS_ROUND2 = {}


def tau_m_of(K):
    """Membrane time constant for a given K (tau_s = tau_m / TAU_RATIO)."""
    return T * np.sqrt(TAU_RATIO) / K


def lr_of(K):
    """Learning rate for a given K."""
    return LR * K / 100 if LR_SCALING else LR


def alpha_theory(K):
    """Capacity predicted by Rubin et al. (2010), with K_d = K / 8 (as in their Fig. 2a)."""
    return np.log(np.log(K / 8)) / (2 * np.log(2)) + 2.58


def default_alphas(data, K):
    """Loads scanned for one data type and K (the same for every K)."""
    return ALPHAS[data]


def jobs(round_=1):
    """All (data, K, alpha) combinations of one round, one cluster array task each."""
    if round_ == 1:
        return [(data, K, a) for data in DATA_TYPES for K in KS for a in default_alphas(data, K)]
    return [(data, K, a) for (data, K), alphas in ALPHAS_ROUND2.items() for a in alphas]


def result_name(data, lr_scaling=LR_SCALING):
    """File name; lr_scaling=False gives the name of the first scan (fixed learning rate)."""
    params = dict(model="tempotron", data=data, N=N, T=T, tau_ratio=TAU_RATIO, lr=LR, mu=MU,
                  decay=TAU_DECAY, n=N_DATASETS, max_epochs=MAX_EPOCHS)
    if lr_scaling:
        params["lr_scaling"] = "K"
    return runner.make_name("capacity_K", **params)


def tasks(Ks, alphas_of_K):
    # Largest alpha first: these runs take longest
    return [dict(K=K, alpha=a, dataset=s) for K in Ks
            for a in sorted(alphas_of_K(K), reverse=True) for s in range(N_DATASETS)]


def make_data(data, P, tau_m, tau_s, rng):
    """Dataset of one task as (ExactData, labels), for the given time constants."""
    if data == "once":
        X, y = tp.make_dataset(N, P, T, rng)
        return tp.prepare_exact(X, T, tau_m, tau_s), y
    if data == "poisson":
        times, affs, y = tp.make_dataset_poisson(N, P, T, rng)
        return tp.prepare_spikes(times, affs, N, T, tau_m, tau_s), y
    raise ValueError(f'Unknown data type "{data}" (use "once" or "poisson")')


def task(K, alpha, dataset, data="once"):
    """Train one dataset at load alpha with the time constants of K."""
    tau_m = tau_m_of(K)
    P = runner.even_P(alpha, N)
    exact_data, y = make_data(data, P, tau_m, tau_m / TAU_RATIO, np.random.default_rng([dataset, 0]))
    w0 = tp.init_weights(N, np.random.default_rng([dataset, 1]), std=W_STD)
    _, h, conv = tp.train_decay_exact(exact_data, y, THETA, lr_ini=lr_of(K), mu=MU, max_epochs=MAX_EPOCHS,
                                      rng=np.random.default_rng([dataset, 2]), w_init=w0,
                                      tau_decay=TAU_DECAY, verbose=0)
    return dict(tau_m=float(tau_m), lr=float(lr_of(K)), epochs=len(h), converged=bool(conv),
                min_errors=int(min(h)))


def load(data="once", lr_scaling=LR_SCALING):
    """Results; lr_scaling=False loads the first scan (fixed learning rate)."""
    return runner.load_results(result_name(data, lr_scaling), "tempotron_capacity_K")


def _arguments(parser):
    parser.add_argument("--data", default="once", choices=DATA_TYPES)
    parser.add_argument("--Ks", type=float, nargs="+", default=KS)
    parser.add_argument("--alphas", type=float, nargs="+", default=None,
                        help="loads for every K (default: ALPHAS)")
    parser.add_argument("--job", type=int, default=None,
                        help="run job number JOB of --list-jobs (sets data, K, alpha and the tag)")
    parser.add_argument("--list-jobs", action="store_true", help="print the jobs and exit")
    parser.add_argument("--round", type=int, default=1, choices=[1, 2],
                        help="which job list --job and --list-jobs use (default: 1)")


def main():
    args = runner.parse_args("Tempotron capacity as a function of K", _arguments)
    if args.list_jobs:
        for i, (data, K, a) in enumerate(jobs(args.round)):
            print(f"{i:3d}: data = {data:7s} K = {K:4g}  tau_m = {tau_m_of(K):5.2f} ms  "
                  f"lr = {lr_of(K):.3g}  alpha = {a}")
        return
    if args.job is not None:
        args.data, K, alpha = jobs(args.round)[args.job]
        Ks, alphas_of_K = [K], lambda K: [alpha]
        args.tag = args.tag or f"K{K:g}_alpha{alpha:g}"
    else:
        Ks = [int(K) if float(K).is_integer() else K for K in args.Ks]
        alphas_of_K = (lambda K: args.alphas) if args.alphas else partial(default_alphas, args.data)
    print(f"Tempotron capacity vs K: data = {args.data}, Ks = {Ks}, N = {N}, lr scaling = {LR_SCALING}, "
          f"{N_DATASETS} datasets, max_epochs = {MAX_EPOCHS}, n_jobs = {args.n_jobs}")
    df = runner.run_experiment(args, result_name(args.data), tasks(Ks, alphas_of_K),
                               partial(task, data=args.data))
    print(runner.summarize(df, ["K", "alpha"])[["n", "frac_converged", "median"]].round(3).to_string())


# Required for parallel processes: worker processes import this file,
# and only the main process may start the scan.
if __name__ == "__main__":
    main()