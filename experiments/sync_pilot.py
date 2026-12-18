"""Pilot: tempotron capacity on patterns with synchronous volleys vs once patterns (local run).

Conditions: once (f_sync = 0) and volleys with f_sync = 0.9 and M = 10, 20, 40 (spaced, random
members, exactly one spike per afferent). N = 500, T = 500 ms, K = 100, alpha = 3.2, 3.5, 3.8,
4 datasets each, at most 3000 epochs.

Every finished run is saved as a small CSV in results/sync_pilot/, so an interrupted pilot
continues where it stopped when the script is started again. At the end all runs are collected
in results/sync_pilot.csv.

Usage (from the project folder):  python -m experiments.sync_pilot
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import models.tempotron as tp
from experiments import runner
from models import sync_patterns as sp

N, T = 500, 500.0
ALPHAS = [3.8, 3.5, 3.2]           # hardest first: they run longest, so the cores stay busy
N_DATASETS = 4
MAX_EPOCHS = 3000
CONDITIONS = {
    "once": dict(n_volleys=1, f_sync=0.0),
    "volleys-M10": dict(n_volleys=10, f_sync=0.9),
    "volleys-M20": dict(n_volleys=20, f_sync=0.9),
    "volleys-M40": dict(n_volleys=40, f_sync=0.9),
}
COMMON = dict(count="once", members="random", timing="spaced", jitter=0.0)
FOLDER = Path("results") / "sync_pilot"


def task(condition, alpha, dataset):
    """Generate one dataset and train the tempotron on it."""
    P = runner.even_P(alpha, N)
    rng = np.random.default_rng([dataset, int(round(alpha * 100)), 0])
    times, affs, y = sp.make_dataset_sync(N, P, T, rng, **CONDITIONS[condition], **COMMON)
    data = tp.prepare_spikes(times, affs, N, T, tp.TAU_M, tp.TAU_S)
    w0 = tp.init_weights(N, np.random.default_rng([dataset, 1]), std=tp.W_STD)
    w, h, conv = tp.train_decay_exact(data, y, tp.THETA, lr_ini=tp.LR, mu=tp.MU, max_epochs=MAX_EPOCHS,
                                      rng=np.random.default_rng([dataset, 2]), w_init=w0,
                                      tau_decay=tp.TAU_DECAY, verbose=0)
    return dict(condition=condition, alpha=alpha, dataset=dataset, P=P, epochs=len(h), converged=bool(conv),
                min_errors=int(min(h)), final_errors=int(h[-1]), w_mean_over_sd=float(w.mean() / w.std()))


def result_path(condition, alpha, dataset):
    return FOLDER / f"{condition}_alpha{alpha}_d{dataset}.csv"


def run_and_save(condition, alpha, dataset):
    """Run one task and save it as its own CSV (skipped if it exists already)."""
    path = result_path(condition, alpha, dataset)
    if not path.exists():
        pd.DataFrame([task(condition, alpha, dataset)]).to_csv(path, index=False)


def collect():
    """All finished runs in one table, also saved as results/sync_pilot.csv."""
    df = pd.concat([pd.read_csv(p) for p in sorted(FOLDER.glob("*.csv"))], ignore_index=True)
    df.to_csv(Path("results") / "sync_pilot.csv", index=False)
    return df


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    jobs = [(c, a, d) for a in ALPHAS for c in CONDITIONS for d in range(N_DATASETS)]
    todo = [j for j in jobs if not result_path(*j).exists()]
    n_jobs = max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(todo)} of {len(jobs)} runs to do, on {n_jobs} cores", flush=True)
    Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_and_save)(*j) for j in todo)

    df = collect()
    table = (df.groupby(["condition", "alpha"])
               .agg(learned=("converged", "mean"), min_errors=("min_errors", "mean"), epochs=("epochs", "median"))
               .unstack("alpha"))
    print(table.loc[list(CONDITIONS)].round(2).to_string())