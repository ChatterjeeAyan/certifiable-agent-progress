"""Independent re-implementation (written from the definitions, without importing certbounds.py or
certlib*.py) of the betting lower confidence bound and of the Monte Carlo checks used in the paper.

Betting bound (Waudby-Smith & Ramdas 2024, JRSS-B, 'Estimating means of bounded random variables by
betting'; one-sided predictable plug-in hedged capital).  For X_1..X_n in [0,1] and candidate mean m,
    K_t(m) = prod_{i<=t} (1 + lam_i(m) (X_i - m)),  lam_i(m) = min( sqrt(2 ln(1/a) / (s2_{i-1} i ln(1+i))), c/m ),
with c = 0.75, mu_t = (1/2 + sum_{i<=t} X_i)/(t+1), s2_t = (1/4 + sum_{i<=t} (X_i - mu_*)^2)/(t+1).
Two conventions for mu_* are implemented:
    'wsr'   : mu_* = mu_i      (the published definition: the plug-in mean *including* X_i)
    'prev'  : mu_* = mu_{i-1}  (the convention used in certbounds.py)
Both make lam_i predictable (it uses s2_{i-1}), so both give valid e-processes.
For i.i.d. X with mean mu, K_n(mu) has expectation <= 1 for every fixed ordering, so the average over
data-independent orderings is an e-value and P(avg K_n(mu) >= 1/a) <= a (Markov).  Each factor is
non-increasing in m, so the rejected set {m: avg K_n(m) >= 1/a} is an interval [0, m*]; the lower bound
is L = m*, computed here by a coarse grid followed by a fine grid inside the bracketing cell (resolution
< 1e-6), together with the conservative grid value (largest rejected point on the coarse grid).
"""
import numpy as np
from scipy import stats

C_TRUNC = 0.75


def orderings(n, n_perm, seed=0, include_identity=True):
    """Orderings: identity followed by n_perm-1 permutations drawn sequentially from default_rng(seed)
    (this reproduces the ordering convention of the stored results); include_identity=False draws all."""
    rng = np.random.default_rng(seed)
    out = [np.arange(n)] if include_identity else []
    while len(out) < n_perm:
        out.append(rng.permutation(n))
    return np.stack(out)


def log_capital(x, ms, alpha, perms, conv="prev"):
    """log of the ordering-averaged capital at each candidate mean in ms. x: (n,), ms: (G,)."""
    x = np.asarray(x, float); ms = np.asarray(ms, float)
    X = x[perms]                                   # (P, n)
    P, n = X.shape
    logK = np.zeros((P, ms.size))
    lnA = np.log(1.0 / alpha)
    s2_prev = np.full(P, 0.25); mu_prev = np.full(P, 0.5)
    sx = np.zeros(P); ssq = np.zeros(P)
    capm = C_TRUNC / np.maximum(ms, 1e-300)
    for t in range(1, n + 1):
        xt = X[:, t - 1]
        lam_a = np.sqrt(2.0 * lnA / (s2_prev * t * np.log1p(t)))          # (P,)
        lam = np.minimum(lam_a[:, None], capm[None, :])                    # (P, G)
        logK += np.log1p(lam * (xt[:, None] - ms[None, :]))
        sx += xt
        mu_t = (0.5 + sx) / (t + 1)
        ssq += (xt - (mu_t if conv == "wsr" else mu_prev)) ** 2
        s2_prev = (0.25 + ssq) / (t + 1)
        mu_prev = mu_t
    mx = logK.max(0)
    return mx + np.log(np.exp(logK - mx).mean(0))


def betting_lcb(x, alpha, n_perm=20, seed=0, conv="prev", coarse=2001, fine=2001, perms=None):
    """Returns (L_refined, L_grid_conservative, L_grid_smallest_nonrejected)."""
    x = np.asarray(x, float); n = len(x)
    if perms is None:
        perms = orderings(n, n_perm, seed)
    thr = np.log(1.0 / alpha)
    g = np.linspace(0, 1, coarse)
    rej = log_capital(x, g, alpha, perms, conv) >= thr
    if not rej.any():
        return 0.0, 0.0, 0.0
    i = np.max(np.nonzero(rej)[0])                 # last rejected coarse point (monotone => prefix)
    assert rej[: i + 1].all(), "rejection set is not an interval"
    if i == coarse - 1:
        return 1.0, 1.0, 1.0
    gf = np.linspace(g[i], g[i + 1], fine)
    rf = log_capital(x, gf, alpha, perms, conv) >= thr
    j = np.max(np.nonzero(rf)[0])
    return float(gf[j]), float(g[i]), float(g[i + 1])


def paired_task_bet(ya, yb, alpha, **kw):
    z = (np.asarray(ya, float) - np.asarray(yb, float) + 1) / 2
    r = betting_lcb(z, alpha, **kw)
    return tuple(2 * v - 1 for v in r)


# ---------------------------------------------------------------- other primitives (independent)
def kl_bern(p, q):
    p = np.asarray(p, float); q = np.clip(np.asarray(q, float), 1e-300, 1 - 1e-16)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(p > 0, p * np.log(p / q), 0.0)
        t2 = np.where(p < 1, (1 - p) * np.log((1 - p) / (1 - q)), 0.0)
    return t1 + t2


def kl_lower(phat, c, iters=100):
    """inf{q in [0, phat]: kl(phat||q) <= c} by bisection."""
    phat = np.asarray(phat, float); c = np.broadcast_to(np.asarray(c, float), phat.shape)
    lo = np.zeros_like(phat); hi = phat.copy()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        far = kl_bern(phat, mid) > c
        lo = np.where(far, mid, lo); hi = np.where(far, hi, mid)
    return hi


def mp_eb_lower(mean, var_unbiased, n, alpha):
    """Maurer & Pontil (2009) Thm 4, one-sided: mean - sqrt(2 V ln(2/a)/n) - 7 ln(2/a)/(3(n-1))."""
    L = np.log(2.0 / alpha)
    return mean - np.sqrt(2 * var_unbiased * L / n) - 7 * L / (3 * (n - 1))


def product_lcb(D, alpha):
    D = np.asarray(D, float); n = D.shape[-1]
    with np.errstate(divide="ignore"):
        s = np.log1p(D).sum(-1)
    return np.exp((np.log(alpha) + s) / n) - 1
