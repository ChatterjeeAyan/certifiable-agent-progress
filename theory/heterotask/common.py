"""Shared exact routines (float64 + optional mpmath checks)."""
import numpy as np
from scipy.stats import binom, beta

def sign_region(N, alpha):
    """R[a, c] = True iff sign test rejects with n+=a, n-=c (a+c<=N)."""
    R = np.zeros((N + 1, N + 1), bool)
    for k in range(N + 1):
        a = np.arange(k + 1)
        pv = binom.sf(a - 1, k, 0.5)
        R[a, k - a] = pv <= alpha
    return R

def crit(k, alpha):
    """c_k = min{x : P(Bin(k,1/2) >= x) <= alpha} (k+1 if none)."""
    x = np.arange(k + 2)
    ok = binom.sf(x - 1, k, 0.5) <= alpha
    return int(x[ok][0])

def alpha_star(N, alpha):
    """max_{k<=N} P(Bin(k,1/2) >= c_k): size of balanced configurations."""
    best, kb = 0.0, 0
    for k in range(1, N + 1):
        c = crit(k, alpha)
        v = binom.sf(c - 1, k, 0.5) if c <= k else 0.0
        if v > best:
            best, kb = v, k
    return best, kb

def joint(p, q):
    N = len(p)
    J = np.zeros((N + 1, N + 1)); J[0, 0] = 1.0
    for pi, qi in zip(p, q):
        new = J * (1 - pi - qi)
        new[1:, :] += J[:-1, :] * pi
        new[:, 1:] += J[:, :-1] * qi
        J = new
    return J

def cp_lcb(x, n, a):
    x = np.asarray(x, float)
    out = np.where(x > 0, beta.ppf(a, np.maximum(x, 1e-300), n - x + 1), 0.0)
    return out

def cp_ucb(x, n, a):
    x = np.asarray(x, float)
    out = np.where(x < n, beta.ppf(1 - a, x + 1, np.maximum(n - x, 1e-300)), 1.0)
    return out

def pb_pmf(ps):
    f = np.array([1.0])
    for p in ps:
        g = np.zeros(len(f) + 1); g[:-1] += f * (1 - p); g[1:] += f * p; f = g
    return f
