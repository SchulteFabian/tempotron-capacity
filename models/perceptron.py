""" Classic perceptron (Rosenblatt) as a reference model. """

import time

import numpy as np


# ---------------------------------------------------------------------------
# Standard parameters (defaults for the experiments in experiments/)
# ---------------------------------------------------------------------------

N = 500                           # input dimension
F = 0.5                           # coding level: probability that an input is active
THETA = 0.0                       # threshold (0 = classic perceptron without bias)
LR = 1.0                          # learning rate (irrelevant for theta = 0: it only rescales w)
W_STD = 1e-3                      # std of the initial weights


# ---------------------------------------------------------------------------
# Dataset, training
# ---------------------------------------------------------------------------


def make_dataset(N, P, rng, f=0.5, kind="binary"):
    """P random input patterns with balanced labels.

    kind
    ----
    "binary"      : x_i = 1 with probability f, else 0 (as before)
    "uniform"     : x_i ~ U(0, 2f), non-negative rates with mean f
    "exponential" : x_i ~ Exp(mean f), non-negative, skewed like firing rates
    "gaussian"    : x_i ~ N(0, 1), the classical Gardner setting (can be negative)

    Returns
    -------
    X : (P, N) float array
    y : (P,) labels in {0, 1}
    """
    assert P % 2 == 0, "P must be even for an exact 50/50 label split"
    if kind == "binary":
        X = (rng.random((P, N)) < f).astype(float)
    elif kind == "uniform":
        X = rng.uniform(0.0, 2 * f, size=(P, N))
    elif kind == "exponential":
        X = rng.exponential(f, size=(P, N))
    elif kind == "gaussian":
        X = rng.standard_normal((P, N))
    else:
        raise ValueError(f"unknown kind: {kind}")
    y = np.repeat([0, 1], P // 2)
    rng.shuffle(y)
    return X, y


def init_weights(N, rng, std=1e-3):
    """Initial weights from a Gaussian with mean 0 and standard deviation std."""
    return rng.normal(0, std, size=N)


def count_errors(w, X, y, theta=0.0):
    """Number of misclassified patterns with frozen weights."""
    return int(np.sum((X @ w >= theta) != y.astype(bool)))


def run_epoch(w, X, y, theta, lr, rng):
    """One online cycle of the classic perceptron rule: w += ± lr * x on errors.

    w is modified in place. Returns the number of errors during the epoch.
    """
    n_errors = 0
    for p in rng.permutation(len(y)):
        fired = X[p] @ w >= theta
        if fired == bool(y[p]):
            continue
        n_errors += 1
        w += (-lr if fired else lr) * X[p]
    return n_errors


def train(X, y, lr, max_epochs, rng, w_init, theta=0.0, verbose=25):
    """Train until an epoch is error-free or max_epochs is reached.

    Returns
    -------
    w, history, converged
    """
    w = w_init.copy()
    history = []
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        n_err = run_epoch(w, X, y, theta, lr, rng)
        history.append(n_err)
        if verbose and epoch % verbose == 0:
            print(f"Epoch {epoch:5d}: {n_err:4d} errors  ({time.time() - t0:.0f} s)")
        if n_err == 0:
            if verbose:
                print(f"Converged after {epoch} epochs ({time.time() - t0:.0f} s)")
            return w, history, True
    if verbose:
        print(f"Not converged after {max_epochs} epochs (min. {min(history)} errors)")
    return w, history, False
