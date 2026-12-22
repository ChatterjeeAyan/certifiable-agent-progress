"""certlib.py -- certificate primitives for "How much of agent-benchmark progress is certifiable?"

All lower confidence bounds (LCBs) are one-sided (1 - delta) bounds.

Complexity conventions (bits b = -log2 prior(h)):
  'pbkl'     : c = (b ln2 + ln(2 sqrt(n)/delta)) / n           (Seeger/Maurer PAC-Bayes-kl form; shared project default)
  'chernoff' : c = (b ln2 + ln(1/delta)) / n                   (Langford Occam via Chernoff-kl; Theorem 1)
  'exact'    : Clopper-Pearson / binomial-tail inversion at level delta * 2^{-b}   (Bernoulli, iid only)
"""
import numpy as np
from scipy import stats

LN2 = np.log(2.0)


def kl_bern(q, p):
    """Binary KL divergence kl(q||p), vectorised, with 0 log 0 = 0."""
    q = np.asarray(q, float); p = np.asarray(p, float)
    p = np.clip(p, 1e-300, 1 - 1e-16)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(q > 0, q * np.log(np.where(q > 0, q, 1) / p), 0.0)
        t2 = np.where(q < 1, (1 - q) * np.log(np.where(q < 1, 1 - q, 1) / (1 - p)), 0.0)
    return t1 + t2


def kl_inv_lower(phat, c, iters=80):
    """inf{ q in [0, phat] : kl(phat || q) <= c } (vectorised bisection)."""
    phat = np.asarray(phat, float); c = np.asarray(c, float)
    phat, c = np.broadcast_arrays(phat, c)
    lo = np.zeros_like(phat); hi = phat.copy()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        bad = kl_bern(phat, mid) > c          # mid too small -> move lo up
        lo = np.where(bad, mid, lo); hi = np.where(bad, hi, mid)
    return hi


def kl_inv_upper(phat, c, iters=80):
    """sup{ q in [phat, 1] : kl(phat || q) <= c }."""
    phat = np.asarray(phat, float); c = np.asarray(c, float)
    phat, c = np.broadcast_arrays(phat, c)
    lo = phat.copy(); hi = np.ones_like(phat)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        bad = kl_bern(phat, mid) > c
        hi = np.where(bad, mid, hi); lo = np.where(bad, lo, mid)
    return lo


def complexity(n, bits, delta, form="pbkl"):
    n = np.asarray(n, float); bits = np.asarray(bits, float)
    if form == "pbkl":
        return (bits * LN2 + np.log(2 * np.sqrt(n) / delta)) / n
    if form == "chernoff":
        return (bits * LN2 + np.log(1 / delta)) / n
    raise ValueError(form)


def lcb(phat, n, bits=0.0, delta=0.05, form="chernoff", successes=None):
    """Occam lower confidence bound on a mean in [0,1].
    form in {'pbkl','chernoff','exact'}; 'exact' needs integer successes (Bernoulli iid)."""
    if form == "exact":
        s = np.asarray(successes if successes is not None else np.rint(np.asarray(phat) * n), float)
        dl = delta * 2.0 ** (-np.asarray(bits, float))
        out = stats.beta.ppf(dl, np.maximum(s, 1e-12), n - s + 1)
        return np.where(s <= 0, 0.0, out)
    return kl_inv_lower(phat, complexity(n, bits, delta, form))


def eb_lcb(mean, var_unbiased, n, bits=0.0, delta=0.05):
    """Maurer-Pontil (2009, Thm 4) empirical-Bernstein LCB for iid [0,1] variables at level delta*2^-b."""
    L = np.log(2.0 / (delta * 2.0 ** (-np.asarray(bits, float))))
    return mean - np.sqrt(2 * var_unbiased * L / n) - 7 * L / (3 * (n - 1))


def paired_lcb_kl(dmean, n, bits=0.0, delta=0.05, form="chernoff"):
    """LCB on E[D], D in [-1,1], via the affine map (D+1)/2 in [0,1]."""
    return 2 * kl_inv_lower((np.asarray(dmean) + 1) / 2, complexity(n, bits, delta, form)) - 1


def paired_lcb_eb(dmean, dvar_unbiased, n, bits=0.0, delta=0.05):
    """Empirical-Bernstein LCB on E[D], D in [-1,1] (range 2 => rescale)."""
    m = (np.asarray(dmean) + 1) / 2; v = np.asarray(dvar_unbiased) / 4
    return 2 * eb_lcb(m, v, n, bits, delta) - 1


def xi_maurer(n):
    """xi(n) = sum_k C(n,k) (k/n)^k (1-k/n)^(n-k) = E exp(n kl(phat||p)) for Bin(n,p) (indep. of p)."""
    k = np.arange(n + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lt = (stats.binom.logpmf(k, n, 0.5) + n * LN2
              + np.where(k > 0, k * np.log(np.where(k > 0, k / n, 1)), 0)
              + np.where(k < n, (n - k) * np.log(np.where(k < n, 1 - k / n, 1)), 0))
    m = lt.max()
    return float(np.exp(m) * np.exp(lt - m).sum())


def breakeven_bits_closed(N, delta=0.05, rho=0.5, form="pbkl"):
    """Bits b* at which full-sample Occam (N episodes, b bits) equals a rho-holdout certificate
    (rho*N fresh episodes, 0 bits) for EQUAL empirical success. Exact for kl-type forms
    because the kl-inverse is strictly monotone in the complexity c."""
    N = np.asarray(N, float)
    if form == "pbkl":
        return (np.log(2 * np.sqrt(rho * N) / delta) / rho - np.log(2 * np.sqrt(N) / delta)) / LN2
    if form == "chernoff":
        return np.log(1 / delta) * (1 / rho - 1) / LN2 + 0 * N
    raise ValueError(form)


def breakeven_bits_exact(N, phat, delta=0.05, rho=0.5):
    """Numerical break-even for exact binomial-tail (Clopper-Pearson) Occam vs CP holdout."""
    from scipy.optimize import brentq
    s_full = phat * N; n_h = rho * N; s_h = phat * n_h
    # continuous-extension CP via beta quantile
    target = stats.beta.ppf(delta, s_h, n_h - s_h + 1)
    f = lambda b: stats.beta.ppf(delta * 2.0 ** (-b), s_full, N - s_full + 1) - target
    if f(0.0) < 0:
        return 0.0
    return brentq(f, 0.0, 200.0)
