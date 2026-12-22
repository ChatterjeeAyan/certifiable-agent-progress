"""Certificates used in the positive-method experiment (delta one-sided). Consistent with the paper's certlib.py:
 * cp_lower(k, n, a)                  Clopper-Pearson lower bound at level a
 * disc_pair_lower(xh, x0, a)         exact discordant-pair certificate (Prop. 5): CP-(n10,N,a/2) - CP+(n01,N,a/2)
 * sign_theta_lower(xh, x0, a)        McNemar-type: CP lower bound on theta = p10/(p10+p01)  (certifies gain>0 iff > 1/2)
 * splitkl_gain_lower(xh, x0, a)      split-kl: kl-inv-lower(E d+) - kl-inv-upper(E d-) with Chernoff complexity, a/2 each
 * klpaired_lower(D, a)               Chernoff-kl on (1+D)/2, D in [-1,1]   (paper Thm. paired (b))
 * kl_mean_lower(v, a)                Chernoff-kl on mean of [0,1] values
 * betting_lower(v, a)                predictable plug-in betting bound on mean of [0,1] values (Waudby-Smith & Ramdas),
                                      final capital averaged over R random orderings (an average of e-values is an e-value)
All take a = delta * pi(h) = delta * 2^-b.
"""
import math
import numpy as np
from scipy import stats

def kl_bern(q, p):
    q = np.clip(q, 0, 1); p = np.clip(p, 1e-300, 1 - 1e-16)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(q > 0, q * np.log(np.where(q > 0, q, 1) / p), 0.0)
        t2 = np.where(q < 1, (1 - q) * np.log(np.where(q < 1, 1 - q, 1) / (1 - p)), 0.0)
    return t1 + t2

def kl_inv_lower(phat, c, iters=100):
    c = min(float(c), 1e4)
    lo, hi = 0.0, float(phat)
    if c <= 0 or phat <= 0: return float(phat) if c <= 0 else 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if kl_bern(phat, mid) > c: lo = mid
        else: hi = mid
    return hi

def kl_inv_upper(phat, c, iters=100):
    c = min(float(c), 1e4)
    lo, hi = float(phat), 1.0
    if c <= 0 or phat >= 1: return float(phat) if c <= 0 else 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if kl_bern(phat, mid) > c: hi = mid
        else: lo = mid
    return lo

def _bisect(f, lo, hi, iters=200):
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid): hi = mid
        else: lo = mid
    return lo, hi

def cp_lower(k, n, a):
    """Clopper-Pearson lower bound: smallest p with P(X >= k | p) >= a. Log-domain bisection when a is tiny (beta.ppf fails)."""
    if k <= 0: return 0.0
    if a > 1e-12:
        v = float(stats.beta.ppf(a, k, n - k + 1))
        if np.isfinite(v): return v
    la = math.log(max(a, 1e-300)) if a > 0 else -690.0
    lo, hi = _bisect(lambda p: stats.binom.logsf(k - 1, n, p) >= la, 0.0, 1.0)
    return lo

def cp_upper(k, n, a):
    """Clopper-Pearson upper bound: largest p with P(X <= k | p) >= a."""
    if k >= n: return 1.0
    if a > 1e-12:
        v = float(stats.beta.ppf(1 - a, k + 1, n - k))
        if np.isfinite(v): return v
    la = math.log(max(a, 1e-300)) if a > 0 else -690.0
    lo, hi = _bisect(lambda p: stats.binom.logcdf(k, n, p) < la, 0.0, 1.0)
    return hi

def disc_pair_lower(xh, x0, a):
    xh = np.asarray(xh); x0 = np.asarray(x0); N = len(xh)
    n10 = int(((xh == 1) & (x0 == 0)).sum()); n01 = int(((xh == 0) & (x0 == 1)).sum())
    return cp_lower(n10, N, a / 2) - cp_upper(n01, N, a / 2)

def sign_theta_lower(xh, x0, a):
    xh = np.asarray(xh); x0 = np.asarray(x0)
    n10 = int(((xh == 1) & (x0 == 0)).sum()); n01 = int(((xh == 0) & (x0 == 1)).sum())
    return cp_lower(n10, n10 + n01, a) if n10 + n01 > 0 else 0.0

def mcnemar_gain_lower(xh, x0, a):
    """POST HOC (not in the pre-registration). Exact conditional McNemar magnitude bound on gain = p10 - p01 = q (2 theta - 1),
    q = p10 + p01 (discordance rate), theta = p10 / q. With probability >= 1 - a both hold: q in [CP-(n_d, N, a/2), CP+(n_d, N, a/2)]
    and theta >= CP-(n10, n_d, a/2) (conditional on n_d; valid unconditionally). Returns the implied lower bound on the gain.
    Positive iff theta_L > 1/2, i.e. the exact one-sided sign test at level a/2 rejects 'gain <= 0'."""
    xh = np.asarray(xh); x0 = np.asarray(x0); N = len(xh)
    n10 = int(((xh == 1) & (x0 == 0)).sum()); n01 = int(((xh == 0) & (x0 == 1)).sum()); nd = n10 + n01
    if nd == 0: return -cp_upper(0, N, a / 2)
    th = cp_lower(n10, nd, a / 2)
    return cp_lower(nd, N, a / 2) * (2 * th - 1) if th > 0.5 else cp_upper(nd, N, a / 2) * (2 * th - 1)

def splitkl_gain_lower(xh, x0, a):
    d = np.asarray(xh, float) - np.asarray(x0, float); n = len(d)
    c = (math.log(2) - math.log(max(a, 1e-300))) / n
    return kl_inv_lower(float(np.maximum(d, 0).mean()), c) - kl_inv_upper(float(np.maximum(-d, 0).mean()), c)

def kl_mean_lower(v, a):
    v = np.asarray(v, float); return kl_inv_lower(float(v.mean()), math.log(1 / a) / len(v))

def klpaired_lower(D, a):
    D = np.asarray(D, float); return 2 * kl_mean_lower((1 + D) / 2, a) - 1

def _bet_logcap(x, m, lam_max_frac=0.5, alpha=0.05):
    """log final capital of the predictable plug-in bettor for H0: E X <= m (bets on X > m)."""
    n = len(x); t = np.arange(1, n + 1)
    mu_hat = (0.5 + np.concatenate([[0], np.cumsum(x)[:-1]])) / t
    sig2 = (0.25 + np.concatenate([[0], np.cumsum((x - mu_hat) ** 2)[:-1]])) / t
    lam = np.sqrt(2 * math.log(1 / alpha) / (n * sig2))
    lam = np.minimum(lam, lam_max_frac / max(m, 1e-12))
    return np.log1p(lam * (x - m)).sum()

def betting_lower(v, a, R=200, step=0.001, seed=0):
    """smallest m on the grid not rejected by the averaged e-value (mean over R orderings of final capital) >= 1/a."""
    v = np.asarray(v, float); rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(v)) for _ in range(R)]
    def rejected(m):
        lc = np.array([_bet_logcap(v[p], m, alpha=a) for p in perms])
        mx = lc.max(); return mx + math.log(np.exp(lc - mx).mean()) >= math.log(1 / a)
    grid = np.arange(0, float(v.mean()) + step, step)
    # rejection is monotone in m for these bets (capital decreasing in m): bisection on the grid
    lo, hi = 0, len(grid) - 1
    if not rejected(grid[0]): return 0.0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if rejected(grid[mid]): lo = mid
        else: hi = mid
    return float(grid[hi])

def betting_paired_lower(D, a, **k):
    D = np.asarray(D, float); return 2 * betting_lower((1 + D) / 2, a, **k) - 1
