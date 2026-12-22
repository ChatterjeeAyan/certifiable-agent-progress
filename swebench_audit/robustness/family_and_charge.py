"""Exploratory (added 16 Dec 2026 after review): (1) total rise at larger charges; (2) simultaneous inference over all ordered pairs of
Verified submissions by a max-|z| task bootstrap (assumes i.i.d. tasks, asymptotic) against the 15.0-bit discordant-pair bound;
(3) the family of 32 adjacent steps only (5 bits); (4) all ordered Multilingual pairs at the repository level (41 repositories).
Run from swebench_audit/."""
import math, sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "src"); sys.path.insert(0, "robustness")
from records_per_date import records
from cumulative_progress import dp, mcn
D0 = .05; rng = np.random.default_rng(3); T0 = pd.read_parquet("data/swebench_tidy.parquet"); out = []
def tab(split):
    T = T0[T0.split == split]; Y = T.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="first").astype(float)
    return Y, T.drop_duplicates("instance_id").set_index("instance_id").repo.reindex(Y.index)
Y, rp = tab("verified"); N = len(Y)
print("(1) total rise, discordant-pair bound", {b: round(100 * dp(374, 0, N, D0 * 2. ** -b), 1) for b in (0, 8, 15.0077, 32, 64, 100, 128, 200)}); lim = [b for b in range(0, 900) if dp(374, 0, N, D0 * 2. ** -b) > 0]; print("largest integer charge", max(lim))
X = Y.fillna(0).values; K = X.shape[1]; print("submissions", K, "missing", int(Y.isna().sum().sum()))
G = X.T @ X; d1 = np.diag(G); n10 = d1[:, None] - G; gain = (n10 - n10.T) / N; var = (n10 + n10.T) / N - gain ** 2; se = np.sqrt(np.maximum(var, 1e-12) / N); iu = np.triu_indices(K, 1); ok = (n10 + n10.T)[iu] >= 10; M = []
for _ in range(2000):
    w = rng.multinomial(N, np.ones(N) / N); W = X * w[:, None]; Gb = X.T @ W; db = np.diag(Gb); nb = db[:, None] - Gb; gb = (nb - nb.T) / N
    M.append(np.abs((gb - gain)[iu] / se[iu])[ok].max())
c = np.quantile(M, .95); print("(2) max-z critical value %.2f; Bonferroni normal %.2f" % (c, stats.norm.isf(D0 / (182 * 181))))
r = records(Y.mean(), False); ix = [list(Y.columns).index(x) for x in r]; R = []
for j in range(1, len(r)):
    for i in range(j):
        a, b = ix[j], ix[i]; R.append((i, j, gain[a, b], gain[a, b] - c * se[a, b], dp(int(n10[a, b]), int(n10[b, a]), N, D0 / (182 * 181)), dp(int(n10[a, b]), int(n10[b, a]), N, D0 / 32), mcn(int(n10[a, b]), int(n10[b, a]), N, D0 / 32 * 2 / 3)))
R = pd.DataFrame(R, columns="i j gain L_boot L_dp L_dp5 L_mc5".split()); A = R[R.j - R.i == 1]
for q in ("L_boot", "L_dp"): print(q, "pairs", (R[q] > 0).sum(), "adjacent", (A[q] > 0).sum(), "smallest certified", R[R[q] > 0].gain.min(), "largest uncertified", R[R[q] <= 0].gain.max(), "first-last", R.iloc[(R.j - R.i).argmax()][q])
print("(3) adjacent steps at 5 bits: dp", (A.L_dp5 > 0).sum(), "mcnemar", (A.L_mc5 > 0).sum())
Y, rp = tab("multilingual"); Z = Y.groupby(rp).mean(); n, K = Z.shape; print("(4) multilingual repos", n, "subs", K); bp = math.log2(K * (K - 1)); U = []
for a in Z:
    for b in Z:
        if a != b and Z[a].mean() > Z[b].mean():
            D = (Z[a] - Z[b]).values; e = {k: float(np.log2(1 + D / k).sum()) if D.min() >= -k - 1e-12 and (D.min() > -k) else -np.inf for k in (1, .5)}
            mix = float(np.log2(np.mean([np.prod(1 + l * D) for l in np.arange(1, 11) / 10]))); n1 = int((Y[a] > Y[b]).sum()); n0 = int((Y[b] > Y[a]).sum())
            U.append(dict(a=a, b=b, env_gain=D.mean(), task_gain=(Y[a] - Y[b]).mean(), worst=D.min(), prod=e[1], mix=mix, prod_c50=e[.5], t_bits=-stats.t.logsf(D.mean() / (D.std(ddof=1) / math.sqrt(n)), n - 1) / math.log(2), L_task_pair=dp(n1, n0, len(Y), D0 * 2 ** -bp)))
U = pd.DataFrame(U).sort_values("prod", ascending=False); U.to_csv("results/robustness/multilingual_pairs.csv", index=False); need = bp + math.log2(20); print("pair charge %.2f need %.2f of %d" % (bp, need, len(U)))
for q in ("prod", "mix", "prod_c50", "t_bits"): print(q, "0 bits", (U[q] >= math.log2(20)).sum(), "pair", (U[q] >= need).sum(), "smallest env gain", U[U[q] >= need].env_gain.min())
print("task-level at pair charge", (U.L_task_pair > 0).sum()); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); print(U.round(3).head(22).to_string())
print(Y.mean().sort_values().round(3).to_string()); rm = records(Y.mean(), False); print("records", rm)
