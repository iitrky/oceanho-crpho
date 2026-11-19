"""Distribution-free calibration: Learn-then-Test risk control and Mondrian conformal thresholds."""
import numpy as np
from scipy.stats import beta, binom


def cp_upper(k, n, delta):
    """Clopper-Pearson (1-delta) upper confidence bound on a binomial rate."""
    if n == 0:
        return 1.0
    return 1.0 if k >= n else beta.ppf(1 - delta, k + 1, n - k)


def ltt_threshold(conf, err, alpha, delta, grid=None, n_min=30):
    """Fixed-sequence Learn-then-Test.

    conf : confidence of each calibration decision, err : 1 if the decision is wrong.
    Returns the smallest lambda (largest coverage) whose selective risk is <= alpha
    with probability >= 1-delta, testing lambdas from strict to lax and stopping at
    the first non-rejected null (binomial-tail p-value).
    """
    if grid is None:
        grid = np.round(np.arange(0.995, 0.299, -0.005), 3)
    lam_star, trace = None, []
    for lam in grid:
        acc = conf >= lam
        n = int(acc.sum())
        k = int(err[acc].sum())
        if n < n_min:
            trace.append((lam, n, k, np.nan))
            continue
        pval = binom.cdf(k, n, alpha)        # H0: risk > alpha
        trace.append((lam, n, k, pval))
        if pval <= delta:
            lam_star = lam
        else:
            break
    return (1.01 if lam_star is None else lam_star), trace


def mondrian_lower(scores_pos, delta_r):
    """Threshold t with P(score < t | positive) <= delta_r (finite-sample)."""
    s = np.sort(scores_pos)
    n = len(s)
    k = int(np.floor(delta_r * (n + 1)))
    if k < 1:
        return -np.inf
    return s[k - 1]


def ece(P, y, n_bins=15):
    conf = P.max(1)
    pred = P.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def reliability(P, y, n_bins=10):
    conf = P.max(1)
    pred = P.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 20:
            out.append((conf[m].mean(), (pred[m] == y[m]).mean(), int(m.sum())))
    return np.array(out)
