"""Adjacent records against cumulative progress (added 16 Dec 2026, exploratory).

Question: how much of the rise of the SWE-bench Verified record is certifiable, as opposed to each record step?
Every ordered pair of the 182 public Verified directories is charged b = log2(182*181) = 15.01 bits, so all statements
at that price hold simultaneously (family-wise level delta = 0.05 over all ordered pairs).

Task level : exact discordant-pair Clopper-Pearson bound (valid for heterogeneous tasks) and McNemar gain bound
             (size valid at alpha for i.i.d. tasks up to the 3/2 factor of Cor. mcnemargain; we run it at level
             2*alpha/3 so that its size claim is valid at alpha).
Repo level : product bound L = (alpha prod(1+D_j))^(1/n) - 1 and the betting bound, at b = 0, 8 and 15.01 bits.

Run from swebench_audit/:  python robustness/cumulative_progress.py
"""
import math, os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "src")
import certbounds as cb
from records_per_date import records
DELTA = 0.05
BPAIR = math.log2(182 * 181)

def cpl(k, n, a): return 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
def cpu(k, n, a): return 1.0 if k == n else float(stats.beta.isf(a, k + 1, n - k))
def dp(n10, n01, N, a): return cpl(n10, N, a / 2) - cpu(n01, N, a / 2)
def mcn(n10, n01, N, a):
    a = a / 2; nd = n10 + n01
    if nd == 0: return -cpu(0, N, a)
    th = cpl(n10, nd, a)
    return (cpl(nd, N, a) if th > .5 else cpu(nd, N, a)) * (2 * th - 1)

def main():
    T = pd.read_parquet("data/swebench_tidy.parquet"); T = T[T.split == "verified"]
    Y = T.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="first").astype(float)
    repo = T.drop_duplicates("instance_id").set_index("instance_id").repo.reindex(Y.index)
    rate = Y.mean(); r = records(rate, False); N = len(Y); rows = []
    for j in range(1, len(r)):
        for i in range(j):
            A, B = Y[r[j]], Y[r[i]]; n10 = int(((A == 1) & (B == 0)).sum()); n01 = int(((A == 0) & (B == 1)).sum())
            D = (A - B).groupby(repo).mean().values; n = len(D)
            row = dict(i=i, j=j, lag=j - i, frm=r[i], to=r[j], r0=rate[r[i]], r1=rate[r[j]], gain=rate[r[j]] - rate[r[i]], n10=n10, n01=n01,
                       env_gain=D.mean(), prod_bits=float(np.log2(1 + D).sum()) if D.min() > -1 else -np.inf)
            for nm, b in (("0", 0), ("8", 8), ("pair", BPAIR)):
                a = DELTA * 2 ** -b
                row["dp_" + nm] = dp(n10, n01, N, a); row["mc_" + nm] = mcn(n10, n01, N, 2 * a / 3)
                row["prodL_" + nm] = (a * np.prod(1 + D)) ** (1 / n) - 1
            rows.append(row)
    P = pd.DataFrame(rows); P.to_csv("results/robustness/cumulative_pairs.csv", index=False)
    print("records", len(r), "pairs", len(P), "bits", BPAIR)
    a = P[(P.i == 0) & (P.j == len(r) - 1)].iloc[0]; print(a.to_string())
    adj = P[P.lag == 1]
    for nm in ("0", "8", "pair"): print("adjacent certified", nm, "dp", (adj["dp_" + nm] > 0).sum(), "mc", (adj["mc_" + nm] > 0).sum(), "prod", (adj["prodL_" + nm] > 0).sum())
    for nm in ("dp_pair", "mc_pair"):
        # longest chain with simultaneous guarantee
        best = {0: 0}; prev = {}
        for j in range(1, len(r)):
            c = [(best[i] + 1, i) for i in range(j) if i in best and P[(P.i == i) & (P.j == j)][nm].iloc[0] > 0]
            c0 = max(c, default=(0, None)); best[j] = c0[0]; prev[j] = c0[1]
        k = max(best, key=lambda t: (best[t], t)); ch = [k]
        while prev.get(ch[-1]) is not None: ch.append(prev[ch[-1]])
        print(nm, "longest chain", best[k], [(r[t], round(rate[r[t]], 3)) for t in ch[::-1]])
        un = P[P[nm] <= 0]; print("  largest uncertified gain", un.gain.max(), "smallest certified", P[P[nm] > 0].gain.min())
    g = P.assign(bin=pd.cut(P.gain, [0, .02, .04, .06, .08, .10, .12, .15, .2, 1])).groupby("bin", observed=True)
    print(g.agg(n=("gain", "size"), dp=("dp_pair", lambda x: (x > 0).mean()), mc=("mc_pair", lambda x: (x > 0).mean()), dp0=("dp_0", lambda x: (x > 0).mean()),prod0=("prodL_0", lambda x: (x > 0).mean()), prod8=("prodL_8", lambda x: (x > 0).mean())).round(2))
    print("env b=0 certified: smallest env gain", P[P.prodL_0 > 0].env_gain.min(), "b=8", P[P.prodL_8 > 0].env_gain.min() if (P.prodL_8 > 0).any() else None, "n cert", (P.prodL_0 > 0).sum(), (P.prodL_8 > 0).sum())
    d = pd.to_datetime([x[:8] for x in r])
    print([(x, round(rate[x], 3)) for x in r])
if __name__ == "__main__": main()
