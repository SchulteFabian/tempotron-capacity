"""Learning-rate check for spike patterns with a given N, rate, regularity k and K.

The initial learning rate is LR_FACTOR times a base value that carries the paper value tp.LR
(Gütig & Sompolinsky 2006: N = 500, one spike per afferent, K = 100) over to the setting:

    base = tp.LR * (K / 100) * (500 / (N * rate))

K / 100 was found in the K scan. 500 / (N * rate): an update shifts V(t_max) by the learning rate
times a sum over all contributing spikes, and their number grows with N * rate. The initial weights
are scaled by sqrt(500 / (N * rate)), so that V has the same size at the start in every setting.

Every (alpha, lr_factor, dataset) is trained once. Good factors: at the lower alpha most datasets
converge in few epochs, at the higher alpha the residual errors are smallest.

Usage (from the project folder):

    python -m experiments.lr_scan_rate --N 200 --rate 1 --n-jobs 7
    python -m experiments.lr_scan_rate --N 200 --rate 20 --k 20 --n-jobs 20
    python -m experiments.lr_scan_rate --N 200 --rate 10 --K 400 --n-jobs 20
"""

from functools import partial

import numpy as np

from experiments import runner
from models import regular_patterns as rp
from models import tempotron as tp

T = tp.T
LR_FACTORS = [0.25, 0.5, 1.0, 2.0, 4.0]
ALPHAS = [2.6, 3.0]
N_DATASETS = 6
MAX_EPOCHS = 3000


def kernel_taus(K):
    """tau_m and tau_s for K = T / sqrt(tau_m tau_s) with tau_m / tau_s = 4."""
    tau_m = 2 * T / K
    return tau_m, tau_m / 4


def base_lr(N, rate, K):
    return tp.LR * (K / 100) * (500 / (N * rate))


def w_std(N, rate):
    return tp.W_STD * np.sqrt(500 / (N * rate))


def result_name(N, rate, k, K):
    return runner.make_name("lr_scan_rate", N=N, rate=rate, k=k, K=K, n=N_DATASETS, max_epochs=MAX_EPOCHS)


def tasks():
    # Largest alpha first: these runs take longest
    return [dict(alpha=a, lr_factor=f, dataset=s) for a in sorted(ALPHAS, reverse=True)
            for f in LR_FACTORS for s in range(N_DATASETS)]


def task(alpha, lr_factor, dataset, N, rate, k, K):
    """Train one dataset of gamma trains (k = 1: Poisson) with initial learning rate lr_factor * base."""
    tau_m, tau_s = kernel_taus(K)
    P = runner.even_P(alpha, N)
    times, affs, y = rp.make_dataset_regular(N, P, T, np.random.default_rng([dataset, 0]), rate, k)
    data = tp.prepare_spikes(times, affs, N, T, tau_m, tau_s)
    w0 = tp.init_weights(N, np.random.default_rng([dataset, 1]), std=w_std(N, rate))
    _, h, conv = tp.train_decay_exact(data, y, tp.THETA, lr_ini=lr_factor * base_lr(N, rate, K), mu=tp.MU,
                                      max_epochs=MAX_EPOCHS, rng=np.random.default_rng([dataset, 2]),
                                      w_init=w0, tau_decay=tp.TAU_DECAY, verbose=0)
    return dict(epochs=len(h), converged=bool(conv), min_errors=int(min(h)))


def load(N, rate, k=1.0, K=100.0):
    return runner.load_results(result_name(N, rate, k, K), "lr_scan_rate")


def _arguments(parser):
    parser.add_argument("--N", type=int, default=200, help="number of afferents")
    parser.add_argument("--rate", type=float, default=1.0, help="spikes per afferent and pattern")
    parser.add_argument("--k", type=float, default=1.0, help="gamma shape (1: Poisson)")
    parser.add_argument("--K", type=float, default=100.0, help="K = T / sqrt(tau_m tau_s)")


def main():
    args = runner.parse_args("Learning-rate check for gamma spike patterns", _arguments)
    print(f"Learning-rate check: N = {args.N}, rate = {args.rate}, k = {args.k}, K = {args.K}, "
          f"base lr = {base_lr(args.N, args.rate, args.K):.3g}, factors = {LR_FACTORS}, alphas = {ALPHAS}, "
          f"{N_DATASETS} datasets, max_epochs = {MAX_EPOCHS}, n_jobs = {args.n_jobs}")
    df = runner.run_experiment(args, result_name(args.N, args.rate, args.k, args.K), tasks(),
                               partial(task, N=args.N, rate=args.rate, k=args.k, K=args.K))
    table = (df.groupby(["alpha", "lr_factor"])
               .agg(learned=("converged", "mean"), median_epochs=("epochs", "median"),
                    min_errors=("min_errors", "mean"))
               .unstack("alpha"))
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()