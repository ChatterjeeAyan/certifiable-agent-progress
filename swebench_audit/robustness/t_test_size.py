"""Size of the one-sided cluster t-test on centred per-repository differences of real SWE-bench Verified pairs.
Pairs: all ordered pairs of submissions whose pooled success differs by at most 2 points. For each pair the 12 per-repository
differences are centred (true mean gain zero) and n repositories are drawn with replacement.
Variants: all 12 repositories; the 3 repositories with < 10 tasks merged into one (10 environments); those 3 dropped (9).
Exact-ish size by Monte Carlo, averaged over pairs. Run from swebench_audit/: python robustness/t_test_size.py"""
import math, numpy as np, pandas as pd
from scipy import stats
rng = np.random.default_rng(1); D0 = .05
T = pd.read_parquet("data/swebench_tidy.parquet"); T = T[T.split == "verified"]
Y = T.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="first").astype(float)
rp = T.drop_duplicates("instance_id").set_index("instance_id").repo.reindex(Y.index); cnt = rp.value_counts(); rate = Y.mean().values
out = []
for var in ("all", "merge<10", "drop<10"):
    g = rp.copy()
    small = cnt.index[cnt < 10]
    if var == "merge<10": g[g.isin(small)] = "small"
    keep = ~rp.isin(small) if var == "drop<10" else rp.notna()
    Z = Y[keep].groupby(g[keep]).mean().values; m = Z.shape[0]
    pairs = [(i, j) for i in range(len(rate)) for j in range(len(rate)) if i != j and abs(rate[i] - rate[j]) <= .02]
    for n in (12, 41, 72):
        acc = {a: [] for a in (D0, D0 / 16, D0 / 256)}
        for k in rng.choice(len(pairs), 1000, replace=False):
            d = Z[:, pairs[k][0]] - Z[:, pairs[k][1]]
            if d.std() < 1e-9: continue
            X = (d - d.mean())[rng.integers(0, m, (20000, n))]; s = X.std(1, ddof=1)
            t = np.where(s > 0, X.mean(1) / np.maximum(s, 1e-12) * math.sqrt(n), np.inf * np.sign(X.mean(1) + 1e-300))
            for a in acc: acc[a].append((t > stats.t.isf(a, n - 1)).mean())
        for a in acc: v = np.array(acc[a]); out.append(dict(variant=var, envs=m, n=n, bits=round(math.log2(D0 / a)), nominal=a, mean_size=v.mean(), ratio=v.mean() / a, median_ratio=np.median(v) / a, share_pairs_over_2x=(v > 2 * a).mean()))
O = pd.DataFrame(out); O.to_csv("results/robustness/t_test_size.csv", index=False); print(len(pairs)); print(O.round(4).to_string())
