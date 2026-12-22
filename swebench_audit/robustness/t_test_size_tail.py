"""Tail of t_test_size.py with more draws (n = 12, 1,000 random pairs, 400,000 draws per pair: 78 expected rejections at the
nominal level for b = 8), so that the share of pairs above twice the level is not Monte Carlo noise. Run from swebench_audit/."""
import math, numpy as np, pandas as pd
from scipy import stats
rng = np.random.default_rng(2); D0, R = .05, 400000
T = pd.read_parquet("data/swebench_tidy.parquet"); T = T[T.split == "verified"]
Y = T.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="first").astype(float)
rp = T.drop_duplicates("instance_id").set_index("instance_id").repo.reindex(Y.index); cnt = rp.value_counts(); rate = Y.mean().values; out = []
P = [(i, j) for i in range(len(rate)) for j in range(len(rate)) if i != j and abs(rate[i] - rate[j]) <= .02]; pick = rng.choice(len(P), 1000, replace=False)
for var in ("all", "merge<10"):
    g = rp.where(~rp.isin(cnt.index[cnt < 10]), "small") if var == "merge<10" else rp; Z = Y.groupby(g).mean().values; m = len(Z); S = []
    for k in pick:
        d = Z[:, P[k][0]] - Z[:, P[k][1]]
        if d.std() < 1e-9: continue
        X = (d - d.mean())[rng.integers(0, m, (R, 12), dtype=np.int8)]; mu = X.mean(1); s = X.std(1, ddof=1)
        t = np.where(s > 1e-12, mu / np.maximum(s, 1e-12) * math.sqrt(12), np.where(mu > 1e-12, np.inf, -np.inf)); S.append([(t > stats.t.isf(D0 / 2 ** b, 11)).mean() / (D0 / 2 ** b) for b in (0, 4, 8)])
    S = np.array(S)
    for i, b in enumerate((0, 4, 8)): out.append(dict(variant=var, envs=m, n=12, bits=b, pairs=len(S), mean_ratio=S[:, i].mean(), median_ratio=np.median(S[:, i]), share_over_2x=(S[:, i] > 2).mean(), share_over_10x=(S[:, i] > 10).mean(), q90=np.quantile(S[:, i], .9)))
O = pd.DataFrame(out); O.to_csv("results/robustness/t_test_size_tail.csv", index=False); print(O.round(3).to_string())
