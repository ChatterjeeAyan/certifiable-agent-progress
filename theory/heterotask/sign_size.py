"""Exact size of the one-sided sign (McNemar) test under heterogeneous independent tasks.

Task i: +1 w.p. p_i, -1 w.p. q_i, 0 otherwise. Null: sum p_i <= sum q_i.
Test: reject iff P(Bin(n+ + n-, 1/2) >= n+) <= alpha.
We search adversarially for sup_{null} P(reject).
"""
import numpy as np
from scipy.stats import binom
from scipy.optimize import minimize
import sys

def joint(p, q):
    N = len(p)
    J = np.zeros((N + 1, N + 1)); J[0, 0] = 1.0
    for pi, qi in zip(p, q):
        new = J * (1 - pi - qi)
        new[1:, :] += J[:-1, :] * pi
        new[:, 1:] += J[:, :-1] * qi
        J = new
    return J

def region(N, alpha):
    R = np.zeros((N + 1, N + 1), bool)
    for a in range(N + 1):
        for c in range(N + 1 - a):
            if binom.sf(a - 1, a + c, 0.5) <= alpha:
                R[a, c] = True
    return R

def size(p, q, R):
    return float((joint(p, q) * R).sum())

def project(x, N):
    # x -> (p, q) on the null boundary sum p = sum q, each p_i + q_i <= 1
    s = 1 / (1 + np.exp(-np.clip(x, -40, 40)))
    p, q = s[:N], s[N:]
    tot = p + q
    over = tot > 1
    p[over] /= tot[over]; q[over] /= tot[over]
    # rescale the side with larger mass down to the boundary
    P, Q = p.sum(), q.sum()
    if P > Q:
        p = p * Q / P
    return p, q

def search(N, alpha, restarts=40, seed=0):
    rng = np.random.default_rng(seed)
    R = region(N, alpha)
    best = (-1.0, None)
    for r in range(restarts):
        x0 = rng.normal(0, 2.5, 2 * N)
        f = lambda x: -size(*project(x, N), R)
        res = minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-10))
        if -res.fun > best[0]:
            best = (-res.fun, project(res.x, N))
    return best

if __name__ == "__main__":
    for N in [6, 8, 10, 14, 20]:
        for alpha in [0.05, 0.02, 0.01]:
            R = region(N, alpha)
            # homogeneous benchmark: best iid null p=q=d/2
            hom = max(size(np.full(N, d / 2), np.full(N, d / 2), R) for d in np.linspace(0.01, 1, 200))
            s, (p, q) = search(N, alpha, restarts=12)
            flag = "VIOLATION" if s > alpha + 1e-9 else ""
            print(f"N={N:2d} alpha={alpha:.3f} hom_max={hom:.5f} adv_max={s:.5f} {flag}")
            if flag:
                print("  p=", np.round(p, 3)); print("  q=", np.round(q, 3))
            sys.stdout.flush()
