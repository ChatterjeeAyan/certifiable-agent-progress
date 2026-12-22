"""T3 ingredients, exact computations.
(a) Hoeffding (1956) one-sided tail domination: for every N<=60, every {0,a,1}
    configuration (s ones, m trials at prob a, N-s-m zeros; by Lemma H3 these
    contain the maximiser of P(S>=c) at fixed mean) and every c >= mu+1,
    P(S>=c) <= P(Bin(N,mu/N)>=c).
(b) Doerr (2018): min_{1<=m<=N-1} P(Bin(N,m/N) > m) >= 1/4.
(c) Exact sup over heterogeneous p of P(LCB_CP(S; level a) > pbar), versus
    the closed form N(1-(1-a)^{1/N}).
"""
import numpy as np
from scipy.stats import binom
from common import cp_lcb

def check_hoeffding(Nmax=60, grid=201):
    worst = -1.0
    for N in range(1, Nmax + 1):
        for s in range(N + 1):
            for m in range(N - s + 1):
                if m == 0:
                    avals = [0.0]
                else:
                    avals = np.linspace(0, 1, grid)
                for a in avals:
                    mu = s + m * a
                    cs = np.arange(int(np.ceil(mu + 1 - 1e-12)), N + 1)
                    if len(cs) == 0:
                        continue
                    lhs = binom.sf(cs - s - 1, m, a) if m > 0 else (cs <= s).astype(float)
                    rhs = binom.sf(cs - 1, N, mu / N)
                    d = np.max(lhs - rhs)
                    worst = max(worst, d)
    return worst

def check_doerr(Nmax=3000):
    mn, arg = 1.0, None
    for N in range(2, Nmax + 1):
        m = np.arange(1, N)
        v = binom.sf(m, N, m / N)
        i = np.argmin(v)
        if v[i] < mn:
            mn, arg = v[i], (N, m[i])
    return mn, arg

def max_tail_fixed_mean(N, mu, c):
    """max over p in [0,1]^N with sum mu of P(S>=c), via {0,a,1} configurations."""
    best = 0.0
    for s in range(0, int(np.floor(mu)) + 1):
        if s >= c:
            return 1.0
        for m in range(0, N - s + 1):
            if m == 0:
                if abs(mu - s) < 1e-15:
                    best = max(best, float(s >= c))
                continue
            a = (mu - s) / m
            if a < 0 or a > 1:
                continue
            best = max(best, binom.sf(c - s - 1, m, a))
    return best

def onesided_sup(N, a):
    """sup_p P(LCB_a(S) > pbar). Event = {S >= c}, c minimal with P_pbar(Bin>=c) < a;
    for fixed c the worst pbar is pbar -> LCB_a(c)^- (closure). Returns (sup, argmax c)."""
    best, cb = 0.0, None
    for c in range(1, N + 1):
        pb = float(cp_lcb(c, N, a))
        v = max_tail_fixed_mean(N, N * pb, c)
        if v > best:
            best, cb = v, c
    return best, cb

if __name__ == "__main__":
    print("(a) max over configs/c>=mu+1 of [PB tail - Bin tail] (should be <=0):", check_hoeffding())
    print("(b) min P(Bin(N,m/N)>m), N<=3000:", check_doerr())
    print("(c) one-sided CP sup under heterogeneity")
    for a in [0.025, 0.025 / 256, 0.025 / 65536, 0.25]:
        for N in [1, 2, 5, 10, 20, 40, 60]:
            s, c = onesided_sup(N, a)
            cf = N * (1 - (1 - a) ** (1 / N))
            print(f"  a={a:.3e} N={N:3d} sup={s:.10e} at c={c}  closed form N(1-(1-a)^(1/N))={cf:.10e}  sup/a={s/a:.8f}")
