"""Exhaustive search of the sign-test size over the reduced family F_N of Lemma 4
(hetero_validity.md): all integer tuples (nA,nB,nC,d+,d-) with nA+nB+nC+d++d- <= N,
min(d+,d-)=0; on each tuple the 2-dim null slice is gridded (G x G) and every tuple
whose grid maximum is >= frac*alpha* is refined by Nelder-Mead from its grid argmax.
Prints alpha* = max_k P(Bin(k,1/2)>=c_k) and the best value found.
usage: python t1_exhaustive.py N alpha [G] [frac] [nsample]
If nsample is given, a uniform random sample of nsample tuples (seed 0) is used instead
of all tuples (used for N=50, 60, where full enumeration is too slow).
"""
import sys, numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from common import sign_region, alpha_star
from reduced import grid_tuple, size_reduced

def tuples(N):
    for nA in range(N + 1):
        for nB in range(N + 1 - nA):
            for nC in range(N + 1 - nA - nB):
                rest = N - nA - nB - nC
                for d in range(-rest, rest + 1):
                    yield (nA, nB, nC, max(d, 0), max(-d, 0))

def refine(R, t, x0):
    nA, nB, nC, dp, dm = t
    if nC == 0 or (nA == 0 and nB == 0):
        return size_reduced(R, nA, x0[0], nB, x0[1], nC, x0[2], dp, dm), tuple(x0)
    def par(u):
        th = np.clip(u[0], 0, 1) if nA > 0 else 0.5
        a = np.clip(u[1], 0, 1) if nB > 0 else 0.0
        return th, a, (nA * (2 * th - 1) + nB * a + dp - dm) / nC
    def f(u):
        th, a, b = par(u)
        if b < 0 or b > 1: return 1.0
        return -size_reduced(R, nA, th, nB, a, nC, b, dp, dm)
    best = (-f([x0[0], x0[1]]), tuple(x0))
    for start in ([x0[0], x0[1]], [x0[0] + 0.01, x0[1] + 0.01], [x0[0] - 0.01, x0[1] + 0.02]):
        r = minimize(f, start, method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-15, maxiter=3000))
        if -r.fun > best[0]: best = (-r.fun, par(r.x))
    return best

def work_grid(args):
    N, alpha, G, chunk = args
    R = sign_region(N, alpha)
    out = []
    for t in chunk:
        v, x = grid_tuple(R, *t, G=G)
        if x is not None: out.append((v, t, x))
    return out

def work_refine(args):
    N, alpha, items = args
    R = sign_region(N, alpha)
    return [(refine(R, t, x), t) for v, t, x in items]

if __name__ == "__main__":
    N = int(sys.argv[1]); alpha = float(sys.argv[2])
    G = int(sys.argv[3]) if len(sys.argv) > 3 else 31
    frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    ast, kst = alpha_star(N, alpha)
    ts = list(tuples(N))
    if len(sys.argv) > 5:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(ts), min(int(sys.argv[5]), len(ts)), replace=False)
        ts = [ts[i] for i in idx]
    with Pool(8) as pool:
        res = [r for part in pool.map(work_grid, [(N, alpha, G, ts[i::256]) for i in range(256)]) for r in part]
        cand = [r for r in res if r[0] >= frac * ast and ast > 0]
        ref = [r for part in pool.map(work_refine, [(N, alpha, cand[i::64]) for i in range(64)]) for r in part]
    gridmax = max(r[0] for r in res)
    if ref:
        (bv, bx), bt = max(ref, key=lambda r: r[0][0])
    else:
        bv, bx, bt = gridmax, None, None
    # best value among tuples that are NOT of the pure balanced form (nA=k, everything else idle)
    print(f"N={N} alpha={alpha:.4g} tuples={len(ts)} refined={len(cand)} alpha*={ast:.10g} (k*={kst}) "
          f"grid_max={gridmax:.10g} refined_max={bv:.10g} at {bt} (th,a,b)={None if bx is None else tuple(round(float(v),6) for v in bx)} "
          f"-> {'EXCEEDS alpha*' if bv > ast * (1 + 1e-9) else 'max<=alpha*'} {'VIOLATION of alpha' if bv > alpha * (1 + 1e-9) else ''}", flush=True)
