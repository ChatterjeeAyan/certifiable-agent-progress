"""certlib_v2.py -- new certificate primitives for theory v2 (results A, B, C).

Imports the original certlib (kl, EB, Occam) unchanged and adds:
  * task_bernstein_within  : Theorem A.1(a) task-level certificate using the WITHIN-environment
                             variance (design effect 1-rho); valid under Model C conditionally on environments.
  * env_eb                 : Theorem A.1(b) environment-level empirical-Bernstein certificate (Maurer-Pontil),
                             variance of cluster means = sigma^2 * Deff / m.
  * product_lcb / product_certifies : Theorem B (Kelly-at-the-boundary / product e-value) certificate.
  * chi2_cluster_mixture   : exact per-environment chi^2 for the Theorem A.2 lower-bound construction.
  * pen_kl                 : Theorem C.1 oracle penalty.
All bounds are one-sided at level alpha = delta * 2^{-bits}.
"""
import numpy as np
from scipy import stats
from certlib import kl_inv_lower, kl_bern, LN2, eb_lcb  # noqa: F401


# ---------------------------------------------------------------- A: task level
def within_var_ucb(Y, sizes, alpha):
    """Upper confidence bound (level alpha) on sigma_w^2 = sum_j (m_j/N) Var(Y | env j).
    Y: (n, m_max) array padded with nan; sizes: (n,) with m_j >= 2.
    Uses disjoint within-cluster pairs W=(Y_a-Y_b)^2/2 in [0,1/2] (unbiased for the
    conditional variance) and a weighted Hoeffding bound. Returns min(ucb, 1/4)."""
    Y = np.asarray(Y, float); sizes = np.asarray(sizes, int)
    N = sizes.sum()
    num = 0.0; s2 = 0.0
    for j, mj in enumerate(sizes):
        p = mj // 2
        a = Y[j, 0:2 * p:2]; b = Y[j, 1:2 * p:2]
        W = 0.5 * (a - b) ** 2
        w = (mj / N) / p
        num += w * W.sum(); s2 += p * w ** 2
    ucb = num + np.sqrt(s2 / 4.0 * np.log(1 / alpha) / 2.0)
    return min(ucb, 0.25)


def within_var_ucb_equal(Y, alpha):
    """Vectorised version for equal cluster sizes: Y shape (..., n, m), m even or odd (>=2).
    Returns ucb with shape Y.shape[:-2]."""
    Y = np.asarray(Y, float)
    n, m = Y.shape[-2], Y.shape[-1]
    p = m // 2
    W = 0.5 * (Y[..., 0:2 * p:2] - Y[..., 1:2 * p:2]) ** 2      # (..., n, p)
    N = n * m
    w = (m / N) / p
    num = w * W.sum(axis=(-1, -2))
    s2 = n * p * w ** 2
    return np.minimum(num + np.sqrt(s2 / 4.0 * np.log(1 / alpha) / 2.0), 0.25)


def task_bernstein_within(phat, var_ucb, N, bits=0.0, delta=0.05):
    """Theorem A.1(a): mu_task >= phat - sqrt(2 V+ L/N) - 2L/(3N), L = ln(2/alpha), alpha=delta 2^-b.
    var_ucb must be computed at level alpha/2 (see task_lcb_within)."""
    L = np.log(2.0 / (delta * 2.0 ** (-np.asarray(bits, float))))
    return phat - np.sqrt(2 * var_ucb * L / N) - 2 * L / (3 * N)


def task_lcb_within_equal(Y, bits=0.0, delta=0.05):
    """Full Theorem A.1(a) certificate for equal cluster sizes. Y shape (..., n, m)."""
    alpha = delta * 2.0 ** (-np.asarray(bits, float))
    n, m = Y.shape[-2], Y.shape[-1]
    V = within_var_ucb_equal(Y, alpha / 2)
    phat = Y.mean(axis=(-1, -2))
    return task_bernstein_within(phat, V, n * m, bits, delta)


# ---------------------------------------------------------------- A: env level
def env_eb(Z, bits=0.0, delta=0.05):
    """Theorem A.1(b) = Maurer-Pontil EB on cluster means Z (..., n)."""
    Z = np.asarray(Z, float); n = Z.shape[-1]
    return eb_lcb(Z.mean(-1), Z.var(-1, ddof=1), n, bits, delta)


def env_kl(Z, bits=0.0, delta=0.05):
    Z = np.asarray(Z, float); n = Z.shape[-1]
    c = (np.asarray(bits, float) * LN2 + np.log(1 / delta)) / n
    return kl_inv_lower(Z.mean(-1), c)


def task_kl(Y, bits=0.0, delta=0.05):
    N = Y.shape[-1] * Y.shape[-2]
    c = (np.asarray(bits, float) * LN2 + np.log(1 / delta)) / N
    return kl_inv_lower(Y.mean(axis=(-1, -2)), c)


# ---------------------------------------------------------------- A: lower bound
def chi2_cluster_mixture(m, p, a, eps):
    """Exact chi^2(P1 || P0) for one environment in the Theorem A.2 construction:
    P0 = 1/2 Bin(m,p-a) + 1/2 Bin(m,p+a); P1 = (1/2-eta) Bin(m,p-a) + (1/2+eta) Bin(m,p+a), eta=eps/(2a)."""
    s = np.arange(m + 1)
    A = stats.binom.pmf(s, m, p - a); B = stats.binom.pmf(s, m, p + a)
    eta = eps / (2 * a)
    P0 = 0.5 * (A + B); D = eta * (B - A)
    ok = P0 > 0
    return float(np.sum(D[ok] ** 2 / P0[ok]))


def chi2_closed_form_bound(m, rho, eps, p=0.5):
    """Theorem A.2 closed-form bound: chi^2_1 <= C_p m eps^2 /(sigma^2 Deff), sigma^2=p(1-p),
    C_{1/2}=2 and C_p=3 otherwise (via Hellinger/Bhattacharyya + trivial bound)."""
    deff = 1 + (m - 1) * rho
    C = 2.0 if abs(p - 0.5) < 1e-12 else 3.0
    return C * m * eps ** 2 / (p * (1 - p) * deff)


def chi2_two_regime_bound(m, rho, eps, p=0.5):
    """Intermediate bound of the proof: chi^2_1 <= (eps^2/sigma^2) * min(1/rho, c m), c=1 (p=1/2) or 2."""
    c = 1.0 if abs(p - 0.5) < 1e-12 else 2.0
    return eps ** 2 / (p * (1 - p)) * np.minimum(1 / rho, c * m)


def lb_eps_env(n, m, rho, k, delta=0.05, beta=0.5, exact=True, p=0.5):
    """Smallest eps compatible with average power 1-beta (Theorem A.2), via exact chi^2 (bisection)
    or the closed form. Returns nan if the bound requires eps > a (outside the construction)."""
    a = np.sqrt(rho * p * (1 - p))
    K = 2.0 ** k
    target = np.log1p(4 * K * (1 - beta - delta) ** 2)   # need n*ln(1+chi2) >= target
    if not exact:
        deff = 1 + (m - 1) * rho
        C = 2.0 if abs(p - 0.5) < 1e-12 else 3.0
        e = np.sqrt(p * (1 - p) * deff * target / (C * n * m))
        return e if e <= a else np.nan
    f = lambda e: n * np.log1p(chi2_cluster_mixture(m, p, a, e)) - target
    if f(a) < 0:
        return np.nan
    lo, hi = 0.0, a
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0: lo = mid
        else: hi = mid
    return hi


# ---------------------------------------------------------------- B
def product_lcb(D, bits=0.0, delta=0.05):
    """Theorem B(i): L = (alpha * prod(1+D_j))^{1/n} - 1, valid level-alpha LCB on Delta_env.
    D: (..., n) per-environment differences in [-1,1]."""
    D = np.asarray(D, float); n = D.shape[-1]
    alpha = delta * 2.0 ** (-np.asarray(bits, float))
    with np.errstate(divide="ignore"):
        lg = np.log1p(D).sum(-1)
    return np.exp((np.log(alpha) + lg) / n) - 1


def product_certifies(D, bits=0.0, delta=0.05):
    """Test version: certify Delta_env > 0 iff sum log2(1+D_j) >= bits + log2(1/delta)."""
    D = np.asarray(D, float)
    with np.errstate(divide="ignore"):
        cap = np.log2(1 + D).sum(-1)
    return cap >= np.asarray(bits, float) + np.log2(1 / delta) - 1e-12


def max_bits_product(eps, n, delta=0.05):
    return n * np.log2(1 + eps) - np.log2(1 / delta)


def max_bits_kl(eps, n, delta=0.05):
    """Chernoff-kl paired certificate at constant D=eps certifies iff n kl((1+eps)/2 || 1/2) > b ln2 + ln(1/delta)."""
    return (n * kl_bern((1 + eps) / 2, 0.5) - np.log(1 / delta)) / LN2


def max_bits_pbkl(eps, n, delta=0.05):
    return (n * kl_bern((1 + eps) / 2, 0.5) - np.log(2 * np.sqrt(n) / delta)) / LN2


def max_bits_eb(eps, n, delta=0.05):
    """EB paired certificate at constant D=eps (zero sample variance): eps - 14 L'/(3(n-1)) > 0, L'=ln(2/alpha)."""
    Lp = 3 * (n - 1) * eps / 14
    return (Lp - np.log(2 / delta)) / LN2


# ---------------------------------------------------------------- C
def pen_kl(mu, bits, N, delta=0.05, delta2=0.05, uniform=False):
    """Theorem C.1 oracle penalty: sqrt(2 mu/N) (sqrt(b ln2 + ln 1/delta) + sqrt(ln 1/delta2'))
    with delta2' = delta2 (fixed comparator) or delta2 * 2^-b (uniform over visited set)."""
    bits = np.asarray(bits, float)
    l2 = np.log(1 / delta2) + (bits * LN2 if uniform else 0.0)
    return np.sqrt(2 * np.asarray(mu) / N) * (np.sqrt(bits * LN2 + np.log(1 / delta)) + np.sqrt(l2))


def hier_bits(is_knob, b_lm, K, lam=0.5):
    """Hierarchical prior pi = lam*Unif(knob grid of size K) + (1-lam)*p_LM(diff).
    Exact b = -log2(lam/K * 1[knob] + (1-lam) 2^{-b_lm}); b_lm=inf for hypotheses outside LM support."""
    is_knob = np.asarray(is_knob, bool); b_lm = np.asarray(b_lm, float)
    pk = np.where(is_knob, lam / K, 0.0)
    pl = (1 - lam) * np.exp2(-b_lm)
    return -np.log2(pk + pl)
