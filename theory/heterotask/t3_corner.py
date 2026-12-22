"""Explicit heterogeneous configurations for the CP bounds.
(1) One-sided CP lower bound on pbar: tasks p=(N*pbar,0,...,0) with pbar -> LCB(1)^-:
    P(LCB(n+) > pbar) = N*pbar -> N(1-(1-a)^{1/N}) > a   (one-sided CP is NOT valid at level a).
(2) Same corner for T3: task 1 has (p1, 1-p1), tasks 2..N have q=1. Then
    P(L > Delta) = p1 -> N(1-(1-alpha/2)^{1/N}) > alpha/2 (but < alpha).
"""
import numpy as np
from common import cp_lcb, cp_ucb, joint
for alpha in [0.05, 0.05 / 256, 0.05 / 65536]:
    a = alpha / 2
    for N in [2, 10, 40, 60]:
        l1 = float(cp_lcb(1, N, a))
        pbar = l1 * (1 - 1e-9)
        p = np.zeros(N); p[0] = N * pbar
        # (1)
        x = np.arange(N + 1)
        J = joint(p, np.zeros(N)); P1 = J[:, 0][cp_lcb(x, N, a) > pbar].sum()
        # (2)
        q = np.ones(N); q[0] = 1 - p[0]
        J = joint(p, q)
        LU = cp_lcb(x, N, a)[:, None] - cp_ucb(x, N, a)[None, :]
        D = p.mean() - q.mean()
        P2 = J[LU > D].sum()
        cf = -N * np.expm1(np.log1p(-a) / N)
        print(f"alpha={alpha:.4g} N={N:2d}: one-sided miscoverage={P1:.10e} (={P1/a:.8f} a); "
              f"T3 miscoverage={P2:.10e} (={P2/alpha:.8f} alpha); N(1-(1-a)^(1/N))={cf:.10e}")
