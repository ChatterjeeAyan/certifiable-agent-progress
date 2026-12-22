"""Adversarial search for the sign-test size in the FULL heterogeneous model
(no use of the reduction lemma), with Model-C structure: J strata, stratum j has
m_j iid tasks with law (p_j, q_j); null boundary sum_j m_j (p_j - q_j) = 0.
Also evaluates structured families. usage: python t1_strata.py N alpha restarts seed
"""
import sys, numpy as np
from scipy.optimize import minimize
from scipy.stats import binom
from common import sign_region, alpha_star

def joint_strata(ms, pj, qj, N):
    J = np.zeros((N + 1, N + 1)); J[0, 0] = 1.0
    for m, p, q in zip(ms, pj, qj):
        for _ in range(m):
            new = J * (1 - p - q)
            new[1:, :] += J[:-1, :] * p
            new[:, 1:] += J[:, :-1] * q
            J = new
    return J

def decode(x, ms):
    s = 1 / (1 + np.exp(-np.clip(x, -30, 30)))
    J = len(ms); pj, qj = s[:J].copy(), s[J:].copy()
    tot = pj + qj; over = tot > 1; pj[over] /= tot[over]; qj[over] /= tot[over]
    P, Q = (ms * pj).sum(), (ms * qj).sum()
    if P > Q: pj *= Q / P
    else: qj *= P / Q if Q > 0 else 1
    return pj, qj

def size(ms, pj, qj, R, N):
    return float((joint_strata(ms, pj, qj, N) * R).sum())

def structured(N, alpha, R):
    best = (0, None)
    # F1: k fair tasks + d deterministic wins + M = N-k-d tasks losing w.p. d/M
    for k in range(N + 1):
        for d in range(0, N - k):
            M = N - k - d
            if M == 0 or d > M: continue
            v = size(np.array([k, d, M]), np.array([.5, 1., 0.]), np.array([.5, 0., d / M]), R, N)
            if v > best[0]: best = (v, ("F1", k, d, M))
    # F2: k tasks p=q=r (grid) + nB tasks win w.p. a + rest lose w.p. b (balancing)
    for k in range(0, N + 1, max(1, N // 15)):
        for nB in range(1, N - k):
            nC = N - k - nB
            for r in [0.5, 0.45, 0.4, 0.3]:
                for a in [0.05, 0.2, 0.5, 0.9, 1.0]:
                    b = nB * a / nC
                    if b > 1: continue
                    v = size(np.array([k, nB, nC]), np.array([r, a, 0.]), np.array([r, 0., b]), R, N)
                    if v > best[0]: best = (v, ("F2", k, nB, nC, r, a, b))
    return best

if __name__ == "__main__":
    N = int(sys.argv[1]); alpha = float(sys.argv[2]); RS = int(sys.argv[3]); seed = int(sys.argv[4])
    R = sign_region(N, alpha); ast, kst = alpha_star(N, alpha)
    rng = np.random.default_rng(seed)
    best = (0, None)
    for r in range(RS):
        J = int(rng.integers(2, 6))
        cuts = np.sort(rng.choice(np.arange(1, N), J - 1, replace=False))
        ms = np.diff(np.concatenate([[0], cuts, [N]])).astype(int)
        x0 = rng.normal(0, 2.5, 2 * J)
        if rng.random() < 0.3:  # start near a fair block
            x0[0] = 0.0; x0[J] = 0.0
        f = lambda z: -size(ms, *decode(z, ms), R, N)
        res = minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=800 * J, xatol=1e-8, fatol=1e-15))
        if -res.fun > best[0]:
            pj, qj = decode(res.x, ms); best = (-res.fun, (ms.tolist(), np.round(pj, 5).tolist(), np.round(qj, 5).tolist()))
    sb = structured(N, alpha, R)
    print(f"N={N} alpha={alpha:.4g} alpha*={ast:.6g} (k*={kst}) strata-search max={best[0]:.6g} ({best[0]/ast:.4f} alpha*) "
          f"structured max={sb[0]:.6g} ({sb[0]/ast if ast>0 else 0:.4f} alpha*) "
          f"{'EXCEEDS alpha*' if max(best[0], sb[0]) > ast * (1 + 1e-9) else 'ok'}", flush=True)
    print("   best strata:", best[1]); print("   best structured:", sb[1], flush=True)
