"""Finite-sample lower confidence bounds used in the SWE-bench retrospective.

All bounds are one-sided (1 - delta) LOWER confidence bounds.
Adaptivity: a hypothesis selected from a countable family with description
length b bits is certified at confidence level delta * 2**-b (Occam / union
bound); for kl-inverse bounds this is the additive complexity term b*ln2.
"""
import numpy as np
from scipy.stats import beta

LN2 = np.log(2.0)


# ---------------------------------------------------------------- Bernoulli
def cp_lower(k, n, delta):
    """Exact one-sided Clopper-Pearson lower bound for a binomial proportion."""
    k = np.asarray(k, float)
    out = np.where(k > 0, beta.ppf(delta, np.maximum(k, 1e-12), n - k + 1), 0.0)
    return out


def cp_upper(k, n, delta):
    k = np.asarray(k, float)
    # isf avoids 1 - delta rounding to 1.0 for tiny delta (large bit budgets)
    return np.where(k < n, beta.isf(delta, k + 1, np.maximum(n - k, 1e-12)), 1.0)


def kl_bern(p, q):
    p = np.clip(p, 0, 1); q = np.clip(q, 1e-15, 1 - 1e-15)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log(p / q), 0.0)
        b = np.where(p < 1, (1 - p) * np.log((1 - p) / (1 - q)), 0.0)
    return a + b


def kl_inv_lower(phat, c, iters=80):
    """inf{q <= phat : kl(phat || q) <= c} by bisection (vectorised)."""
    phat = np.atleast_1d(np.asarray(phat, float)); c = np.broadcast_to(np.asarray(c, float), phat.shape)
    lo = np.zeros_like(phat); hi = phat.copy()
    for _ in range(iters):
        mid = (lo + hi) / 2
        bad = kl_bern(phat, mid) > c      # mid too far below phat
        lo = np.where(bad, mid, lo); hi = np.where(bad, hi, mid)
    return hi


def kl_inv_upper(phat, c, iters=80):
    return 1 - kl_inv_lower(1 - np.asarray(phat, float), c, iters)


def maurer_c(n, delta, bits=0.0):
    """Complexity term (b ln2 + ln(2 sqrt(n)/delta)) / n  (Maurer 2004; Occam)."""
    return (bits * LN2 + np.log(2 * np.sqrt(n) / delta)) / n


# ---------------------------------------------------------------- [0,1]-valued
def kl_lower_bounded(x, delta, bits=0.0):
    """kl-inverse lower bound on E[X] for i.i.d. X in [0,1] (Maurer's lemma)."""
    x = np.asarray(x, float); n = len(x)
    return float(kl_inv_lower(x.mean(), maurer_c(n, delta, bits))[0])


def eb_lower(x, delta, bits=0.0):
    """Empirical-Bernstein lower bound (Maurer & Pontil 2009, Thm 4), X in [0,1]."""
    x = np.asarray(x, float); n = len(x)
    L = np.log(2.0 / delta) + bits * LN2
    V = x.var(ddof=1)
    return float(x.mean() - np.sqrt(2 * V * L / n) - 7 * L / (3 * (n - 1)))


def betting_lower(x, delta, bits=0.0, n_perm=200, grid=2001, seed=0, trunc=0.75):
    """Predictable-plug-in hedged betting lower bound on E[X], X in [0,1]
    (Waudby-Smith & Ramdas 2024, one-sided PrPl-EB bets).  The capital is
    averaged over n_perm fixed random orderings (an average of e-values is an
    e-value), and m is rejected when the averaged capital >= 2**bits / delta.
    Returns the smallest non-rejected m on the grid (conservative)."""
    x = np.asarray(x, float); n = len(x)
    alpha = delta * 2.0 ** (-bits)
    rng = np.random.default_rng(seed)
    ms = np.linspace(0, 1, grid)[None, :]               # candidate means (1 x grid)
    X = np.stack([x] + [x[rng.permutation(n)] for _ in range(n_perm - 1)])  # (n_perm x n)
    cap_m = trunc / np.maximum(ms, 1e-12)
    caps = np.zeros((n_perm, grid))
    mu_hat = np.full((n_perm, 1), 0.5); s2 = np.full((n_perm, 1), 0.25)
    sum_x = np.zeros((n_perm, 1)); sum_sq = np.zeros((n_perm, 1))
    L = np.log(1 / alpha)
    for t in range(1, n + 1):
        xt = X[:, t - 1:t]
        lam = np.minimum(np.sqrt(2 * L / (s2 * t * np.log(1 + t))), cap_m)   # predictable bet
        caps += np.log1p(lam * (xt - ms))
        sum_x += xt
        sum_sq += (xt - mu_hat) ** 2
        mu_hat = (0.5 + sum_x) / (t + 1)
        s2 = (0.25 + sum_sq) / (t + 1)
    # average capital in a numerically stable way
    mx = caps.max(axis=0)
    avgK = np.exp(mx) * np.exp(caps - mx).mean(axis=0)
    rejected = avgK >= 1 / alpha
    # lower bound: smallest m that is NOT rejected (capital decreasing in m)
    idx = np.argmax(~rejected)
    return float(ms[0, idx])


# ---------------------------------------------------------------- paired
def paired_task_bounds(ya, yb, delta, bits=0.0):
    """Lower bounds on mu(A) - mu(B) from paired Bernoulli outcomes on the same tasks.
    cp_disc : CP lower on P(A=1,B=0) minus CP upper on P(A=0,B=1), each at alpha/2 (exact, union)
    kl      : Maurer kl-inverse on (D+1)/2 in [0,1]
    eb      : empirical Bernstein on (D+1)/2
    """
    ya = np.asarray(ya, int); yb = np.asarray(yb, int); n = len(ya)
    alpha = delta * 2.0 ** (-bits)
    n10 = int(((ya == 1) & (yb == 0)).sum()); n01 = int(((ya == 0) & (yb == 1)).sum())
    cpd = float(cp_lower(n10, n, alpha / 2) - cp_upper(n01, n, alpha / 2))
    z = (ya - yb + 1) / 2.0
    kl = 2 * kl_lower_bounded(z, delta, bits) - 1
    eb = 2 * eb_lower(z, delta, bits) - 1
    return dict(n10=n10, n01=n01, diff=(n10 - n01) / n, lb_cp_disc=cpd, lb_kl=kl, lb_eb=eb)


def paired_env_bounds(ma, mb, delta, bits=0.0, n_perm=200):
    """Lower bounds on mu_env(A) - mu_env(B) from per-cluster mean differences in [-1,1]."""
    d = np.asarray(ma, float) - np.asarray(mb, float)
    z = (d + 1) / 2
    return dict(diff=float(d.mean()),
                lb_kl=2 * kl_lower_bounded(z, delta, bits) - 1,
                lb_eb=2 * eb_lower(z, delta, bits) - 1,
                lb_bet=2 * betting_lower(z, delta, bits, n_perm=n_perm) - 1)
