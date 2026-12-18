"""Tempotron capacity on Gaussian spike patterns that differ only in the number of hills of V(t).

All patterns: N = 200 afferents, T = 500 ms, gamma renewal spike trains (models/regular_patterns.py)
with `rate` spikes per afferent and pattern. The learning rate and the initial weights are scaled to
the setting as in experiments/lr_scan_rate.py, with the factor 2 found there.

Conditions (CONDITIONS), all at K = 100 unless stated:
  poisson-r{1,5,10,20}   Poisson trains (k = 1): about 16 hills at every rate
  regular-r{5,10,20}     nearly periodic trains (k = 20): about 18, 21, 29 hills
  control-r{10,20}       the spike counts of the regular trains, but uniform times: about 16 hills,
                         the same count statistics as regular (main comparison: regular vs control)
  poisson-r10-K{25,50,200,400}   Poisson trains at rate 10 with other kernels: more hills via K,
                         while the kernel windows stay densely filled

Seeds: the patterns of a dataset depend only on the dataset, the initial weights and the
presentation order as in the other scans.

Result: one row per (condition, alpha, dataset) with epochs, converged, min_errors and the spike
statistics of the patterns (rate, fano, p_silent) and the learned weights (mean / sd).

Usage (from the project folder):

    python -m experiments.rate_capacity --list-jobs
    python -m experiments.rate_capacity --job 3                       # one job (condition, alpha)
    python -m experiments.rate_capacity --n-datasets 2 --max-epochs 300 --alphas 3.0 --n-jobs 7   # quick test

On the cluster: cluster/rate_capacity.sbatch (one array task per job), then
    python -m experiments.rate_capacity --merge
"""

from functools import partial

import numpy as np

from experiments import runner
from experiments.lr_scan_rate import base_lr, kernel_taus, w_std
from models import regular_patterns as rp
from models import tempotron as tp

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

N, T = 200, tp.T
N_DATASETS = 20
MAX_EPOCHS = 20000
LR_FACTOR = 2.0                                   # best factor in all learning-rate checks
ALPHAS = [2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]


def cond(rate, k=1.0, shuffle=False, K=100.0):
    return dict(rate=rate, k=k, shuffle=shuffle, K=K)


CONDITIONS = {
    # rate x regularity at K = 100
    "poisson-r1": cond(1),
    "poisson-r5": cond(5),
    "poisson-r10": cond(10),
    "poisson-r20": cond(20),
    "regular-r5": cond(5, k=20),
    "regular-r10": cond(10, k=20),
    "regular-r20": cond(20, k=20),
    "control-r10": cond(10, k=20, shuffle=True),
    "control-r20": cond(20, k=20, shuffle=True),
    # more hills via the kernel, with densely filled windows
    "poisson-r10-K25": cond(10, K=25),
    "poisson-r10-K50": cond(10, K=50),
    "poisson-r10-K200": cond(10, K=200),
    "poisson-r10-K400": cond(10, K=400),
}


def result_name(n_datasets=N_DATASETS, max_epochs=MAX_EPOCHS):
    return runner.make_name("capacity_rate", N=N, T=T, lr_factor=LR_FACTOR, n=n_datasets, max_epochs=max_epochs)


def jobs():
    """All (condition, alpha) combinations, one cluster array task each."""
    return [(c, a) for c in CONDITIONS for a in ALPHAS]


def tasks(conditions, alphas, n_datasets=N_DATASETS):
    # Largest alpha first: these runs take longest
    return [dict(condition=c, alpha=a, dataset=s) for c in conditions
            for a in sorted(alphas or ALPHAS, reverse=True) for s in range(n_datasets)]


def make_patterns(condition, P, dataset):
    """Spike patterns (times, affs) and labels y of one dataset."""
    c = CONDITIONS[condition]
    return rp.make_dataset_regular(N, P, T, np.random.default_rng([dataset, 0]), c["rate"], c["k"], c["shuffle"])


def task(condition, alpha, dataset, max_epochs=MAX_EPOCHS):
    """Generate one dataset of one condition at load alpha and train the tempotron on it."""
    c = CONDITIONS[condition]
    tau_m, tau_s = kernel_taus(c["K"])
    P = runner.even_P(alpha, N)
    times, affs, y = make_patterns(condition, P, dataset)
    counts = np.array([np.bincount(a, minlength=N) for a in affs])
    data = tp.prepare_spikes(times, affs, N, T, tau_m, tau_s)
    w0 = tp.init_weights(N, np.random.default_rng([dataset, 1]), std=w_std(N, c["rate"]))
    w, h, conv = tp.train_decay_exact(data, y, tp.THETA, lr_ini=LR_FACTOR * base_lr(N, c["rate"], c["K"]),
                                      mu=tp.MU, max_epochs=max_epochs, rng=np.random.default_rng([dataset, 2]),
                                      w_init=w0, tau_decay=tp.TAU_DECAY, verbose=0)
    return dict(epochs=len(h), converged=bool(conv), min_errors=int(min(h)),
                rate=float(counts.mean()), fano=float(counts.var() / counts.mean()),
                p_silent=float((counts == 0).mean()), w_mean_over_sd=float(w.mean() / w.std()))


def load(n_datasets=N_DATASETS, max_epochs=MAX_EPOCHS):
    return runner.load_results(result_name(n_datasets, max_epochs), "rate_capacity")


def _arguments(parser):
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--alphas", type=float, nargs="+", default=None, help="loads (default: ALPHAS)")
    parser.add_argument("--job", type=int, default=None,
                        help="run job number JOB of --list-jobs (sets condition, alpha and the tag)")
    parser.add_argument("--list-jobs", action="store_true", help="print the jobs and exit")
    parser.add_argument("--n-datasets", type=int, default=N_DATASETS, help="datasets per point (part of the file name)")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="epoch budget (part of the file name)")


def main():
    args = runner.parse_args("Tempotron capacity on Gaussian patterns with different numbers of hills", _arguments)
    if args.list_jobs:
        for i, (c, a) in enumerate(jobs()):
            print(f"{i:3d}: condition = {c:20s} alpha = {a}")
        return
    conditions, alphas = args.conditions, args.alphas
    if args.job is not None:
        c, a = jobs()[args.job]
        conditions, alphas = [c], [a]
        args.tag = args.tag or f"{c}_alpha{a:g}"
    print(f"Tempotron capacity on gamma patterns: conditions = {conditions}, alphas = {alphas or ALPHAS}, "
          f"N = {N}, {args.n_datasets} datasets, max_epochs = {args.max_epochs}, n_jobs = {args.n_jobs}")
    df = runner.run_experiment(args, result_name(args.n_datasets, args.max_epochs),
                               tasks(conditions, alphas, args.n_datasets),
                               partial(task, max_epochs=args.max_epochs))
    print(runner.summarize(df, ["condition", "alpha"])[["n", "frac_converged", "median"]].round(3).to_string())


# Required for parallel processes: worker processes import this file,
# and only the main process may start the scan.
if __name__ == "__main__":
    main()