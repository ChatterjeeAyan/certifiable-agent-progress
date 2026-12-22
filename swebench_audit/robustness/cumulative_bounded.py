"""Repository-level certificates for cumulative progress under a bounded loss (exploratory, added 16 Dec 2026).
For every pair of Verified records (cumulative_progress.py) and an assumed worst repository loss c, the product bet with
stake 1/c gives  L_c = (alpha * prod_j (c + D_j))^(1/n) - c,  valid when D_j >= -c (Prop. bounded, shifted null).
Also the one-sided t-test and the adjacent steps at the pair charge. Run from swebench_audit/."""
import math, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "src"); sys.path.insert(0, "robustness")
from records_per_date import records
BP = math.log2(182 * 181); CS = (1, .5, .25, .1, .05)
T = pd.read_parquet("data/swebench_tidy.parquet"); T = T[T.split == "verified"]
Y = T.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="first").astype(float)
repo = T.drop_duplicates("instance_id").set_index("instance_id").repo.reindex(Y.index); r = records(Y.mean(), False); rows = []
small = repo.map(repo.value_counts()).lt(10); rows = []
for pool in (0, 1):
    g = repo.where(~small, "small") if pool else repo
    for j in range(1, len(r)):
        for i in range(j):
            D = (Y[r[j]] - Y[r[i]]).groupby(g).mean().values; n = len(D); row = dict(pooled=pool, i=i, j=j, n=n, env_gain=D.mean(), worst=D.min(), sd=D.std(ddof=1))
            for c in CS:
                ok = D.min() >= -c - 1e-12
                row[f"bits_{c}"] = float(np.log2(np.maximum(1 + D / c, 1e-300)).sum()) if ok else -np.inf
                for nm, b in (("0", 0), ("8", 8), ("pair", BP)): row[f"L_{c}_{nm}"] = (.05 * 2. ** -b * np.prod(D + c)) ** (1 / n) - c if ok else -1.
            row["t_bits"] = -stats.t.logsf(D.mean() / (D.std(ddof=1) / math.sqrt(n)), n - 1) / math.log(2)
            for nm, b in (("0", 0), ("8", 8), ("pair", BP)): row["tL_" + nm] = D.mean() - stats.t.isf(.05 * 2. ** -b, n - 1) * D.std(ddof=1) / math.sqrt(n)
            rows.append(row)
P = pd.DataFrame(rows); P.to_csv("results/robustness/cumulative_bounded.csv", index=False)
pd.set_option("display.width", 250)
for pool in (0, 1):
    Q = P[P.pooled == pool]; a = Q[(Q.i == 0) & (Q.j == Q.j.max())].iloc[0]; print("=== pooled", pool); print(a.round(3).to_string())
    for c in CS: print("c", c, "consistent", (Q.worst >= -c - 1e-12).sum(), "pairs certified 0/8/pair", [(Q[f"L_{c}_{k}"] > 0).sum() for k in ("0", "8", "pair")], "smallest env gain", [round(Q[Q[f"L_{c}_{k}"] > 0].env_gain.min(), 3) for k in ("0", "8", "pair")], "adjacent", [(Q[(Q.j - Q.i == 1)][f"L_{c}_{k}"] > 0).sum() for k in ("0", "8", "pair")])
    print("t", [(Q[f"tL_{k}"] > 0).sum() for k in ("0", "8", "pair")])
D = (Y[r[-1]] - Y[r[0]]).groupby(repo).mean(); print(D.round(2).to_dict())
