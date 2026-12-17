"""Tempotron capacity on spike patterns with synchronous volleys (models/sync_patterns.py).

Every pattern: N = 500 afferents, T = 500 ms, on average one spike per afferent, of which a
fraction f_sync lies in n_volleys volleys (here M = 20, f_sync = 0.7, no jitter) and the rest
is background. K = 100 and the standard learning parameters, as in the other capacity scans.
The fraction of datasets learned within the epoch budget is measured as a function of the
load alpha = P / N.

Conditions (CONDITIONS):
  poisson-ref               Rubin's Poisson patterns (models.tempotron.make_dataset_poisson)
  once-ref                  exactly one spike per afferent, no volleys (f_sync = 0)
  once-random-uniform       one spike per afferent; volleys from random afferents at uniform times
  once-groups6-spaced       one spike per afferent; volleys from 6 fixed groups, evenly spaced
  poisson-random-spaced     Poisson counts; volleys from random afferents, evenly spaced
  poisson-groups20-uniform  Poisson counts; volleys from 20 fixed groups at uniform times
(see the module docstring of models/sync_patterns.py for the options)

Seeds: the patterns of a dataset depend only on the dataset (the same random stream in every
condition), the initial weights and the presentation order as in the other scans.

Result: one row per (condition, alpha, dataset) with epochs, converged, min_errors and the
spike statistics of the patterns (rate, fano, p_silent, max_count).

Usage (from the project folder):

    python -m experiments.sync_capacity --list-jobs
    python -m experiments.sync_capacity --job 3                       # one job (condition, alpha)
    python -m experiments.sync_capacity --n-datasets 2 --max-epochs 2000 --alphas 3.0 --n-jobs 7   # quick test

On the cluster: cluster/sync_capacity.sbatch (one array task per job), then
    python -m experiments.sync_capacity --merge
"""

from functools import partial

import numpy as np

from experiments import runner
from models import sync_patterns as sp
from models import tempotron as tp

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

N, T = tp.N, tp.T                                # 500 afferents, 500 ms
N_DATASETS = 20
MAX_EPOCHS = 20000
ALPHAS = [2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0]   # wide: the capacity of fixed groups may drop

VOLLEYS = dict(n_volleys=20, f_sync=0.7, jitter=0.0)

# None: Rubin's Poisson patterns; otherwise the options of sync_patterns.make_dataset_sync
CONDITIONS = {
    "poisson-ref": None,
    "once-ref": dict(count="once", n_volleys=1, f_sync=0.0),
    "once-random-uniform": dict(count="once", members="random", timing="uniform", **VOLLEYS),
    "once-groups6-spaced": dict(count="once", members="groups", n_groups=6, timing="spaced", **VOLLEYS),
    "poisson-random-spaced": dict(count="poisson", members="random", timing="spaced", **VOLLEYS),
    "poisson-groups20-uniform": dict(count="poisson", members="groups", n_groups=20, timing="uniform", **VOLLEYS),
}


def result_name(n_datasets=N_DATASETS, max_epochs=MAX_EPOCHS):
    return runner.make_name("capacity_sync", N=N, T=T, n=n_datasets, max_epochs=max_epochs)


def jobs():
    """All (condition, alpha) combinations, one cluster array task each."""
    return [(c, a) for c in CONDITIONS for a in ALPHAS]


def tasks(conditions, alphas, n_datasets=N_DATASETS):
    # Largest alpha first: these runs take longest
    return [dict(condition=c, alpha=a, dataset=s) for c in conditions
            for a in sorted(alphas or ALPHAS, reverse=True) for s in range(n_datasets)]


def make_patterns(condition, P, dataset):
    """Spike patterns (times, affs) and labels y of one dataset."""
    rng = np.random.default_rng([dataset, 0])
    if CONDITIONS[condition] is None:
        return tp.make_dataset_poisson(N, P, T, rng)
    return sp.make_dataset_sync(N, P, T, rng, **CONDITIONS[condition])


def task(condition, alpha, dataset, max_epochs=MAX_EPOCHS):
    """Generate one dataset of one condition at load alpha and train the tempotron on it."""
    P = runner.even_P(alpha, N)
    times, affs, y = make_patterns(condition, P, dataset)
    counts = np.array([np.bincount(a, minlength=N) for a in affs])
    data = tp.prepare_spikes(times, affs, N, T, tp.TAU_M, tp.TAU_S)
    w0 = tp.init_weights(N, np.random.default_rng([dataset, 1]), std=tp.W_STD)
    w, h, conv = tp.train_decay_exact(data, y, tp.THETA, lr_ini=tp.LR, mu=tp.MU, max_epochs=max_epochs,
                                      rng=np.random.default_rng([dataset, 2]), w_init=w0,
                                      tau_decay=tp.TAU_DECAY, verbose=0)
    return dict(epochs=len(h), converged=bool(conv), min_errors=int(min(h)),
                rate=float(counts.mean()), fano=float(counts.var() / counts.mean()),
                p_silent=float((counts == 0).mean()), max_count=float(counts.max(axis=1).mean()),
                w_mean_over_sd=float(w.mean() / w.std()))


def load(n_datasets=N_DATASETS, max_epochs=MAX_EPOCHS):
    return runner.load_results(result_name(n_datasets, max_epochs), "sync_capacity")


def _arguments(parser):
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--alphas", type=float, nargs="+", default=None, help="loads (default: ALPHAS)")
    parser.add_argument("--job", type=int, default=None,
                        help="run job number JOB of --list-jobs (sets condition, alpha and the tag)")
    parser.add_argument("--list-jobs", action="store_true", help="print the jobs and exit")
    parser.add_argument("--n-datasets", type=int, default=N_DATASETS, help="datasets per point (part of the file name)")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="epoch budget (part of the file name)")


def main():
    args = runner.parse_args("Tempotron capacity on spike patterns with synchronous volleys", _arguments)
    if args.list_jobs:
        for i, (c, a) in enumerate(jobs()):
            print(f"{i:3d}: condition = {c:26s} alpha = {a}")
        return
    conditions, alphas = args.conditions, args.alphas
    if args.job is not None:
        c, a = jobs()[args.job]
        conditions, alphas = [c], [a]
        args.tag = args.tag or f"{c}_alpha{a:g}"
    print(f"Tempotron capacity on volley patterns: conditions = {conditions}, alphas = {alphas or ALPHAS}, "
          f"N = {N}, {args.n_datasets} datasets, max_epochs = {args.max_epochs}, n_jobs = {args.n_jobs}")
    df = runner.run_experiment(args, result_name(args.n_datasets, args.max_epochs),
                               tasks(conditions, alphas, args.n_datasets),
                               partial(task, max_epochs=args.max_epochs))
    print(runner.summarize(df, ["condition", "alpha"])[["n", "frac_converged", "median"]].round(3).to_string())


# Required for parallel processes: worker processes import this file,
# and only the main process may start the scan.
if __name__ == "__main__":
    main()