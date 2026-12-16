"""Spike statistics of the patterns of every condition of experiments/rnn_capacity.py.

For every condition and a few datasets, the patterns are generated exactly as in the capacity
scan (same seeds, weights built from P_FULL = 1500 patterns, i.e. alpha = 3.0), and the
statistics are computed on the first P_STAT of them (the weights of the Hebbian conditions
depend on all P_FULL inputs and labels, the statistics only need a sample):

  rate            spikes per neuron and pattern
  rate_on/off     the same for neurons whose input bit is 1 / 0 (how strongly x shapes the pattern)
  p_silent        fraction of (neuron, pattern) pairs without a spike (Poisson with rate 1: 0.37)
  fano            Fano factor of the spike counts of all (neuron, pattern) pairs
  max_count       largest number of spikes of one neuron in one pattern (bursts)
  rsync_blocks    Rsync of Zemliak et al. (traces: spike trains convolved with exp(-t / 3 ms)),
                  for groups of 10 neurons with consecutive indices = the clusters of the
                  clustered networks (for all other conditions just arbitrary groups)
  rsync_mixed     Rsync of groups of 10 neurons from 10 different clusters (control);
                  independent neurons give 1 / 10 for both
  corr_blocks/    mean pairwise correlation of spike counts in 10 ms bins, within the groups
  corr_mixed      of consecutive neurons and within the mixed groups
  repeat_corr     correlation of the spike counts of every (neuron, pattern) between two runs with
                  the same inputs and network but new noise: 1 = the pattern is fixed by x,
                  0 = pure noise (how reliably a pattern could be recognised again)
  label_auc       how well the total spike count of a pattern separates the labels (area under
                  the ROC curve; 0.5 = no label information in the rate, 1 = perfect)

The capacity itself comes from the capacity scan (experiments/rnn_capacity.py).

Usage (from the project folder; ~10 min with 7 cores):

    python -m experiments.rnn_statistics --n-jobs 7
"""

import numpy as np
import torch
from scipy.stats import mannwhitneyu

from experiments import runner
from experiments import rnn_capacity as rc
from models import rnn

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

N = rc.N
P_FULL = 1500           # patterns from which the (Hebbian) weights are built: alpha = 3.0
P_STAT = 200            # patterns on which the statistics are computed
N_DATASETS = 5
GROUP = 10              # group size for Rsync and correlations (= cluster size)
TAU_RSYNC = 3.0         # ms, kernel of the Rsync traces (Zemliak et al.)
RES_RSYNC = 0.5         # ms, time grid of the Rsync traces


def result_name():
    return runner.make_name("statistics_rnn", N=N, P=P_FULL, n_stat=P_STAT, n=N_DATASETS)


def tasks(conditions):
    return [dict(condition=c, dataset=s) for c in conditions for s in range(N_DATASETS)]


def events_from_lists(times, affs):
    """Spike lists (times, affs) -> events (steps, patterns, neurons), as from rnn.simulate_network."""
    k = np.concatenate([np.round(np.asarray(t) / rnn.DT) for t in times]).astype(int)
    p = np.concatenate([np.full(len(t), i) for i, t in enumerate(times)])
    n = np.concatenate(affs).astype(int)
    order = np.argsort(k, kind="stable")
    return tuple(torch.as_tensor(a[order], dtype=torch.long) for a in (k, p, n))


def rsync(events, P, N, groups, tau_k=TAU_RSYNC, res=RES_RSYNC):
    """Rsync (Zemliak et al. 2024): Var_t(mean trace of a group) / mean_i Var_t(trace_i),
    averaged over patterns and groups. Traces: spike trains convolved with exp(-t / tau_k)
    on a res-ms grid. Computed in one pass over time, without storing the traces."""
    k_ev, p_ev, n_ev = events
    n_bins = int(round(rnn.T / res))
    b_ev = (k_ev * rnn.DT / res).long().clamp(max=n_bins - 1)
    order = torch.argsort(b_ev, stable=True)
    b_ev, p_ev, n_ev = b_ev[order], p_ev[order], n_ev[order]
    bounds = torch.searchsorted(b_ev, torch.arange(n_bins + 1))
    n_groups = int(groups.max()) + 1
    member = (groups[:, None] == torch.arange(n_groups)[None, :]).float()        # (N, G)
    size = member.sum(dim=0)
    decay = float(np.exp(-res / tau_k))
    v = torch.zeros(P, N)
    s1, s2 = torch.zeros(P, N), torch.zeros(P, N)
    g1, g2 = torch.zeros(P, n_groups), torch.zeros(P, n_groups)
    for b in range(n_bins):
        v *= decay
        lo, hi = int(bounds[b]), int(bounds[b + 1])
        if hi > lo:
            v.index_put_((p_ev[lo:hi], n_ev[lo:hi]), torch.ones(hi - lo), accumulate=True)
        s1 += v
        s2 += v * v
        m = v @ member / size
        g1 += m
        g2 += m * m
    var_i = s2 / n_bins - (s1 / n_bins) ** 2                  # (P, N) variance of every trace
    var_m = g2 / n_bins - (g1 / n_bins) ** 2                  # (P, G) variance of the group means
    mean_var = var_i @ member / size                          # (P, G)
    ok = mean_var > 1e-12
    return (var_m[ok] / mean_var[ok]).mean().item()


def simulate(condition, dataset, noise_seed):
    """Spike events of the first P_STAT patterns of one dataset (as in the capacity scan), with X and y."""
    c = rc.CONDITIONS[condition]
    X = torch.bernoulli(torch.full((P_FULL, N), 0.5), generator=torch.Generator().manual_seed(1000 * dataset))
    y = np.random.default_rng([dataset, 3]).permutation(np.repeat([0, 1], P_FULL // 2))
    W = rc.make_network(c["net"], X, y, 1000 * dataset + 1)
    drive = rc.make_drive(c["encoder"], X[:P_STAT], c["level"], noise_seed)
    events, _ = rnn.simulate_network(drive, W)
    return events, X[:P_STAT], y[:P_STAT]


def task(condition, dataset):
    torch.set_num_threads(1)
    if rc.CONDITIONS[condition] is None:                      # Rubin's Poisson patterns
        times, affs, y = rc.make_patterns(condition, P_FULL, dataset)
        events = events_from_lists(times[:P_STAT], affs[:P_STAT])
        X, y, repeat = None, y[:P_STAT], None
    else:
        events, X, y = simulate(condition, dataset, 1000 * dataset + 2)
        repeat, _, _ = simulate(condition, dataset, 1000 * dataset + 7)
    counts = rnn.spike_counts(events, P_STAT, N).float()
    blocks = torch.arange(N) // GROUP                         # = clusters of the clustered networks
    mixed = torch.arange(N) % (N // GROUP)                    # one neuron from each of 10 clusters
    corr_blocks, _ = rnn.synchrony(events, P_STAT, N, blocks)
    corr_mixed, _ = rnn.synchrony(events, P_STAT, N, mixed)
    total = counts.sum(dim=1).numpy()
    u = mannwhitneyu(total[y == 1], total[y == 0]).statistic
    row = dict(rate=counts.mean().item(), p_silent=(counts == 0).float().mean().item(),
               fano=(counts.var() / counts.mean()).item(), max_count=counts.max().item(),
               rsync_blocks=rsync(events, P_STAT, N, blocks), rsync_mixed=rsync(events, P_STAT, N, mixed),
               corr_blocks=corr_blocks, corr_mixed=corr_mixed,
               label_auc=float(u / ((y == 1).sum() * (y == 0).sum())),
               rate_on=np.nan, rate_off=np.nan, repeat_corr=np.nan)
    if X is not None:
        counts_2 = rnn.spike_counts(repeat, P_STAT, N).float()
        row.update(rate_on=counts[X == 1].mean().item(), rate_off=counts[X == 0].mean().item(),
                   repeat_corr=torch.corrcoef(torch.stack([counts.flatten(), counts_2.flatten()]))[0, 1].item())
    return row


def load():
    return runner.load_results(result_name(), "rnn_statistics")


def _arguments(parser):
    parser.add_argument("--conditions", nargs="+", default=list(rc.CONDITIONS), choices=list(rc.CONDITIONS))


def main():
    args = runner.parse_args("Spike statistics of the RNN patterns", _arguments)
    print(f"Statistics of the RNN patterns: {len(args.conditions)} conditions, {N_DATASETS} datasets, "
          f"weights from {P_FULL} patterns, statistics on {P_STAT}, n_jobs = {args.n_jobs}")
    df = runner.run_experiment(args, result_name(), tasks(args.conditions), task)
    cols = ["rate", "rate_on", "rate_off", "p_silent", "fano", "max_count", "rsync_blocks", "rsync_mixed",
            "corr_blocks", "corr_mixed", "repeat_corr", "label_auc"]
    print(df.groupby("condition")[cols].mean().loc[[c for c in rc.CONDITIONS if c in set(df["condition"])]]
          .round(3).to_string())


# Required for parallel processes: worker processes import this file,
# and only the main process may start the scan.
if __name__ == "__main__":
    main()