"""Adversarial search for the exact miscoverage of the T3 bound
   L = LCB_CP(n+; alpha/2) - UCB_CP(n-; alpha/2)
under heterogeneous independent tasks (strata with multiplicities).
Miscoverage = P(L > Delta), Delta = pbar - qbar. We evaluate P(L > Delta + 1e-12) (strict). [old: closure
P(L >= Delta - 1e-13) (= limit from parameters approaching a discontinuity), which
upper-bounds the miscoverage at nearby parameters.
usage: python t3_joint.py N alpha restarts seed
"""
import sys, numpy as np
from scipy.optimize import minimize
from common import cp_lcb, cp_ucb, joint

def miscov(p, q, LU, N, tol=1e-12):
    J = joint(p, q)
    D = p.mean() - q.mean()
    return float(J[LU > D + tol].sum())

def decode(x, ms):
    N = sum(ms)
    s = 1 / (1 + np.exp(-np.clip(x, -40, 40)))
    J = len(ms)
    pj, qj = s[:J], s[J:]
    tot = pj + qj; over = tot > 1
    pj = pj.copy(); qj = qj.copy(); pj[over] /= tot[over]; qj[over] /= tot[over]
    p = np.repeat(pj, ms); q = np.repeat(qj, ms)
    return p, q

def homogeneous_max(N, LU, G=400):
    best = 0
    for pp in np.linspace(0, 1, G):
        for qq in np.linspace(0, 1 - pp, max(2, int(G * (1 - pp)))):
            v = miscov(np.full(N, pp), np.full(N, qq), LU, N)
            best = max(best, v)
    return best

if __name__ == "__main__":
    N = int(sys.argv[1]); alpha = float(sys.argv[2]); R = int(sys.argv[3]); seed = int(sys.argv[4])
    a = alpha / 2
    x = np.arange(N + 1)
    LU = cp_lcb(x, N, a)[:, None] - cp_ucb(x, N, a)[None, :]
    LU = np.where(x[:, None] + x[None, :] <= N, LU, -9)  # infeasible cells
    rng = np.random.default_rng(seed)
    best = (0, None)
    for r in range(R):
        J = rng.integers(1, 5)
        cuts = np.sort(rng.choice(np.arange(1, N), J - 1, replace=False)) if J > 1 else []
        ms = np.diff(np.concatenate([[0], cuts, [N]])).astype(int)
        if rng.random() < 0.5:  # a singleton stratum
            ms = np.concatenate([[1], ms]); ms[-1] -= 1; ms = ms[ms > 0]
        x0 = rng.normal(0, 3, 2 * len(ms))
        f = lambda z: -miscov(*decode(z, ms), LU, N)
        res = minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-8, fatol=1e-14))
        if -res.fun > best[0]:
            p, q = decode(res.x, ms)
            best = (-res.fun, (ms, np.unique(np.round(p, 8)), np.unique(np.round(q, 8)), res.x))
    hom = homogeneous_max(N, LU, G=120)
    cf = alpha / 2 + N * (1 - (1 - alpha / 2) ** (1 / N))
    print(f"N={N} alpha={alpha:.4g}: homogeneous max={hom:.6g} ({hom/alpha:.4f} alpha), "
          f"heterogeneous search max={best[0]:.6g} ({best[0]/alpha:.4f} alpha), proven bound={cf:.6g} "
          f"{'VIOLATION' if best[0] > alpha * (1 + 1e-9) else 'ok'}")
    if best[1] is not None:
        ms, pu, qu, z = best[1]
        p, q = decode(z, ms)
        print("   strata sizes", ms, " p_j", np.round(1/(1+np.exp(-z[:len(ms)])),6), " p,q per stratum:",
              [(round(p[i],6), round(q[i],6)) for i in np.cumsum(ms) - 1])
