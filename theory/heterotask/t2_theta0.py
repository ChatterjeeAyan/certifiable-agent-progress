"""T2 ingredient: conditional binomial test of H0: sum p_i <= th0 * sum (p_i+q_i)
(reject iff P(Bin(D, th0) >= n+) <= alpha), heterogeneous tasks. Exhaustive search over the
reduced family (types A/B/C + deterministic, as in Lemma 4, valid for any th0), compared with
alpha*(th0) = max_k P(Bin(k,th0) >= c_k(th0)). usage: python t2_theta0.py N alpha th0
"""
import sys, numpy as np
from scipy.stats import binom
from scipy.optimize import minimize

def region(N, alpha, th0):
    R = np.zeros((N + 1, N + 1), bool)
    for k in range(N + 1):
        a = np.arange(k + 1); R[a, k - a] = binom.sf(a - 1, k, th0) <= alpha
    return R

def astar(N, alpha, th0):
    best = 0
    for k in range(1, N + 1):
        x = np.arange(k + 2); t = binom.sf(x - 1, k, th0); ok = t <= alpha
        if ok.any(): best = max(best, t[ok][0] if x[ok][0] <= k else 0)
    return best

def size(R, nA, th, nB, a, nC, b, dp, dm):
    pA = binom.pmf(np.arange(nA + 1), nA, th); pB = binom.pmf(np.arange(nB + 1), nB, a); pC = binom.pmf(np.arange(nC + 1), nC, b)
    x = np.arange(nA + 1)[:, None, None]; y = np.arange(nB + 1)[None, :, None]; z = np.arange(nC + 1)[None, None, :]
    return float(np.einsum('x,y,z,xyz->', pA, pB, pC, R[x + y + dp, nA - x + z + dm]))

if __name__ == "__main__":
    N = int(sys.argv[1]); alpha = float(sys.argv[2]); th0 = float(sys.argv[3])
    R = region(N, alpha, th0); ast = astar(N, alpha, th0)
    G = np.linspace(0, 1, 26); best = (0, None)
    for nA in range(N + 1):
        for nB in range(N + 1 - nA):
            for nC in range(N + 1 - nA - nB):
                rest = N - nA - nB - nC
                for dp in range(rest + 1):
                    for dm in range(rest + 1 - dp):
                        # constraint: nA(th-th0) + (1-th0)(nB a + dp) - th0 (nC b + dm) = 0
                        for th in (np.union1d(G, [th0]) if nA else [th0]):
                            for a in (G if nB else [0.0]):
                                lhs = nA * (th - th0) + (1 - th0) * (nB * a + dp) - th0 * dm
                                if nC == 0:
                                    if abs(lhs) > 1e-12: continue
                                    b = 0.0
                                else:
                                    b = lhs / (th0 * nC)
                                    if b < 0 or b > 1: continue
                                v = size(R, nA, th, nB, a, nC, b, dp, dm)
                                if v > best[0]: best = (v, (nA, th, nB, a, nC, b, dp, dm))
    print(f"N={N} alpha={alpha} th0={th0}: alpha*(th0)={ast:.8g}  reduced-grid max={best[0]:.8g}  at {best[1]}  "
          f"{'EXCEEDS alpha*' if best[0] > ast * (1 + 1e-9) else 'ok'} {'VIOLATION' if best[0] > alpha * (1 + 1e-9) else ''}", flush=True)
