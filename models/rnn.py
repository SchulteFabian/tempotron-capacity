"""Recurrent network of LIF neurons that turns input vectors into spike patterns for the tempotron.

Every neuron i is driven by bit i of a binary input vector x (through an encoder, e.g. a
constant current I0 + gain * x_i plus noise) and by the other neurons through recurrent
weights W. All P input vectors are simulated at once, as (P, N) tensors, with Euler steps
of DT ms over [0, T). The output is one spike pattern per input vector, as spike lists
(times, affs) in the format of models.tempotron.make_dataset_poisson, so it can be passed
directly to tp.prepare_spikes.

Model of neuron j (all times in ms, resting potential 0, threshold THETA):

    TAU_M dV_j/dt = -V_j + I_ext_j(t) + s_j(t)
    TAU_SYN ds_j/dt = -s_j,   s_j jumps by W[j, k] when neuron k spikes
    V_j >= THETA: spike, reset to 0, refractory for T_REF ms

The network runs for BURN ms before t = 0, so that it starts in its steady state.
"""

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

T = 500.0          # pattern duration in ms (as for the tempotron)
DT = 0.1           # ms, Euler time step
TAU_M = 20.0       # ms, membrane time constant of the network neurons
TAU_SYN = 5.0      # ms, decay of the recurrent (and Poisson input) synaptic current
THETA = 1.0        # threshold
T_REF = 2.0        # ms, refractory period
BURN = 100.0       # ms simulated before t = 0

# Encoder setting with 1 spike per neuron and pattern and Fano factor ~1 without recurrence
I0, GAIN, SIGMA = 0.467, 0.1, 0.2


# ---------------------------------------------------------------------------
# Encoders: external current for every time step
# ---------------------------------------------------------------------------

class NoisyCurrent:
    """Constant current I0 + gain * x plus white noise of strength sigma.

    Without threshold, V would fluctuate around I0 + gain * x with standard deviation sigma.
    """

    def __init__(self, X, gen, I0=I0, gain=GAIN, sigma=SIGMA):
        self.shape = X.shape
        self.I = I0 + gain * X
        self.noise_amp = sigma * (2 * TAU_M / DT) ** 0.5
        self.gen = gen

    def step(self):
        """External current for the next time step, shape (P, N)."""
        return self.I + self.noise_amp * torch.randn(self.shape, generator=self.gen)


class PoissonCurrent:
    """Poisson input spikes with rate r0 + dr * x (per ms), filtered by an exponential synapse (jump J)."""

    def __init__(self, X, gen, r0, dr, J):
        self.shape = X.shape
        self.rate = r0 + dr * X
        self.J = J
        self.gen = gen
        self.s = torch.zeros(self.shape)

    def step(self):
        """External current for the next time step, shape (P, N)."""
        in_spikes = torch.bernoulli(self.rate * DT, generator=self.gen)
        self.s = self.s - DT / TAU_SYN * self.s + self.J * in_spikes
        return self.s


# ---------------------------------------------------------------------------
# Recurrent weights
# ---------------------------------------------------------------------------

def lognormal(mean, sd, size, gen):
    """Positive random numbers with the given mean and standard deviation (lognormal); sd = 0: constant."""
    if sd == 0:
        return torch.full(size, float(mean))
    s2 = torch.log(torch.tensor(1 + (sd / mean) ** 2))
    m = torch.log(torch.tensor(float(mean))) - s2 / 2
    return torch.exp(m + s2.sqrt() * torch.randn(size, generator=gen))


def make_weights(N, gen, n_clusters=1, p_in=0.1, p_out=None, q_in=0.0, q_out=None,
                 w_E=1.0, sd_E=0.0, w_I=1.0, sd_I=0.0):
    """Random recurrent weights with optional cluster structure (stochastic block model).

    The N neurons are split into n_clusters equal clusters (neuron i belongs to cluster
    i * n_clusters // N). Every ordered pair (j, k), j != k, gets independently
      an excitatory connection with probability p (p_in within a cluster, p_out between),
      an inhibitory connection with probability q (q_in within, q_out between),
      no connection otherwise (requires p + q <= 1).
    p_out = None means p_out = p_in, q_out = None means q_out = q_in: no cluster structure.

    Excitatory weights are lognormal with mean w_E and standard deviation sd_E, inhibitory
    weights minus lognormal with mean w_I and sd_I.

    Returns W (N, N), W[j, k] = jump of the synaptic current of j when k spikes, and cluster_of (N,).
    """
    p_out = p_in if p_out is None else p_out
    q_out = q_in if q_out is None else q_out
    for p, q in [(p_in, q_in), (p_out, q_out)]:
        if p + q > 1:
            raise ValueError("p + q must not exceed 1")
    cluster_of = torch.arange(N) * n_clusters // N
    same = cluster_of[:, None] == cluster_of[None, :]
    p = torch.where(same, torch.tensor(p_in), torch.tensor(p_out))
    q = torch.where(same, torch.tensor(q_in), torch.tensor(q_out))
    off_diag = ~torch.eye(N, dtype=torch.bool)
    u = torch.rand(N, N, generator=gen)
    exc = (u < p) & off_diag
    inh = (u >= p) & (u < p + q) & off_diag
    W = torch.zeros(N, N)
    W[exc] = lognormal(w_E, sd_E, (int(exc.sum()),), gen)
    W[inh] = -lognormal(w_I, sd_I, (int(inh.sum()),), gen)
    return W, cluster_of


def label_hebbian_weights(X, y, c, shuffle_gen=None):
    """Recurrent weights from a label-modulated Hebbian rule (built from the input patterns).

    M = sum_mu s_mu xi^mu (xi^mu)^T with centred inputs xi = x - 1/2 and s_mu = +1 for label 1,
    -1 for label 0: for a label-1 pattern, neurons with the same bit excite each other and
    neurons with different bits inhibit each other; for label 0 the other way round.
    W = c / N * M / std(M) (zero diagonal), so the typical weight is c / N for every P.

    shuffle_gen : a torch.Generator to shuffle the labels first (control: same statistics,
                  no information about the true labels); None uses the true labels.
    """
    y = torch.as_tensor(y, dtype=torch.float32)
    s = 2 * y - 1
    if shuffle_gen is not None:
        s = s[torch.randperm(len(s), generator=shuffle_gen)]
    xi = X - 0.5
    M = (xi * s[:, None]).T @ xi
    M.fill_diagonal_(0.0)
    off_diag = ~torch.eye(X.shape[1], dtype=torch.bool)
    return c / X.shape[1] * M / M[off_diag].std()


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_network(drive, W=None, burn=BURN, n_record=0):
    """N LIF neurons for P patterns at once, optionally connected by recurrent weights W.

    drive    : encoder object; drive.step() gives the external current (P, N) of the next step
    W        : (N, N) recurrent weights or None
    burn     : ms simulated before t = 0
    n_record : record V(t) of the first n_record patterns (for plots)

    Returns events = (steps, patterns, neurons) of all spikes in [0, T) (spike time = step * DT),
    and V_rec (n_steps, n_record, N).
    """
    P, N = drive.shape
    n_steps = int(round(T / DT))
    n_burn = int(round(burn / DT))
    V = torch.zeros(P, N)
    s_rec = torch.zeros(P, N)
    ref = torch.zeros(P, N)
    ev = torch.empty((3, 4 * P * N), dtype=torch.int32)   # rows: step, pattern, neuron; room for 4 spikes per neuron 
    n_ev = 0
    V_rec = torch.zeros(n_steps, n_record, N)
    with torch.no_grad():
        for k in range(-n_burn, n_steps):
            I_ext = drive.step()
            s_rec = s_rec - DT / TAU_SYN * s_rec
            V = V + DT / TAU_M * (-V + I_ext + s_rec)
            V = torch.where(ref > 0, torch.zeros_like(V), V)
            ref = ref - DT
            spiked = V >= THETA
            if k >= 0 and n_record:
                V_rec[k] = V[:n_record]
            if spiked.any():
                if k >= 0:
                    idx = spiked.nonzero()                 # (n, 2): pattern, neuron of each spike
                    n = idx.shape[0]
                    while n_ev + n > ev.shape[1]:          # full: double the storage (rare)
                        ev = torch.cat([ev, torch.empty_like(ev)], dim=1)
                    ev[0, n_ev:n_ev + n] = k
                    ev[1:, n_ev:n_ev + n] = idx.T
                    n_ev += n
                V = torch.where(spiked, torch.zeros_like(V), V)
                ref = torch.where(spiked, torch.full_like(ref, T_REF), ref)
                if W is not None:
                    s_rec = s_rec + spiked.float() @ W.T
    events = tuple(ev[i, :n_ev].long() for i in range(3))
    return events, V_rec


def to_spike_lists(events, P):
    """Spike events -> lists (times, affs), one array per pattern, as from tp.make_dataset_poisson."""
    k_ev, p_ev, n_ev = (e.numpy() for e in events)
    t_ev = k_ev * DT
    order = np.argsort(p_ev, kind="stable")
    t_ev, p_ev, n_ev = t_ev[order], p_ev[order], n_ev[order]
    bounds = np.searchsorted(p_ev, np.arange(P + 1))
    times = [t_ev[bounds[p]:bounds[p + 1]].astype(float) for p in range(P)]
    affs = [n_ev[bounds[p]:bounds[p + 1]].astype(int) for p in range(P)]
    return times, affs


def spike_counts(events, P, N):
    """(P, N) tensor: number of spikes of neuron i in pattern p."""
    _, p_ev, n_ev = events
    return torch.bincount(p_ev * N + n_ev, minlength=P * N).reshape(P, N)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def binned_counts(events, P, N, bin_ms=10.0):
    """(P, n_bins, N) tensor: spikes of every neuron in every time bin of every pattern."""
    k_ev, p_ev, n_ev = events
    n_bins = int(round(T / bin_ms))
    b = (k_ev * DT / bin_ms).long().clamp(max=n_bins - 1)
    idx = (p_ev * n_bins + b) * N + n_ev
    return torch.bincount(idx, minlength=P * n_bins * N).reshape(P, n_bins, N).float()


def synchrony(events, P, N, groups, bin_ms=10.0):
    """Mean correlation of binned spike counts: (pairs in the same group, pairs in different groups).

    Within every pattern the counts of each neuron are centred over time, so only joint
    fluctuations in time count.
    """
    B = binned_counts(events, P, N, bin_ms)
    B = B - B.mean(dim=1, keepdim=True)
    cov = torch.einsum("pbi,pbj->ij", B, B) / (P * B.shape[1])
    sd = cov.diagonal().clamp(min=1e-12).sqrt()
    R = cov / torch.outer(sd, sd)
    same = groups[:, None] == groups[None, :]
    off_diag = ~torch.eye(N, dtype=torch.bool)
    return R[same & off_diag].mean().item(), R[~same].mean().item()


def tune_level(make_drive, W, lo, hi, target=1.0, n_iter=9):
    """Bisection on the drive level q (e.g. I0 or r0) so that the network fires `target` spikes
    per neuron and pattern on average.

    make_drive(q) must return a new encoder with level q, always with the same noise seed;
    the mean spike count must increase with q, and [lo, hi] must contain the answer.
    """
    for _ in range(n_iter):
        mid = (lo + hi) / 2
        drive = make_drive(mid)
        events, _ = simulate_network(drive, W)
        P, N = drive.shape
        if spike_counts(events, P, N).float().mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def tune_I0(X, W, gen_seed=0, lo=0.0, hi=0.8, target=1.0, n_iter=9, gain=GAIN, sigma=SIGMA):
    """Bisection on I0 of NoisyCurrent so that the network fires `target` spikes per neuron and pattern."""
    return tune_level(lambda q: NoisyCurrent(X, torch.Generator().manual_seed(gen_seed), I0=q, gain=gain, sigma=sigma),
                      W, lo, hi, target, n_iter)