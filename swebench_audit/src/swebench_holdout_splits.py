"""Full-sample versus pre-registered 50/50 holdout certificates over random task splits.

For each benchmark split, draw R uniformly random 50/50 partitions of the task set
(the same partition for every submission). For each submission and partition:
  holdout certificate  L_H = CP lower bound (b = 0) on the held-out half,
  full-sample cert.    L_F(b) = CP lower bound on all N tasks at level delta * 2**-b.
Report, averaged over partitions: the per-partition median of L_H over submissions,
the fraction of submissions with L_F(b) > L_H (strict) for b in BITS, the same with the
PAC-Bayes-kl form on both sides, and the fraction of submissions whose held-out half is
easier than the full set. Also re-evaluates the single SHA-256 partition used in
swebench_progress.py (instance_id hash mod 2 == 1 is held out).

Seed: numpy.random.default_rng(SEED) with SEED = 20270122, one generator per split,
spawned in the fixed order verified, lite, multilingual.
Inputs : swebench_tidy.parquet, swebench_submissions.csv
Outputs: holdout_random_splits.csv (one row per split x partition), holdout_random_summary.csv
"""
import hashlib, os, sys
import numpy as np, pandas as pd
sys.path.append(os.getcwd())
import certbounds as cb

DELTA = 0.05
BITS = [0, 8, 16]
R = 500
SEED = 20270122

T = pd.read_parquet("swebench_tidy.parquet").sort_values(["split", "submission", "instance_id"])
S = pd.read_csv("swebench_submissions.csv")
ok = S[S.status == "ok"]


def analyse(Y, masks):
    """Y: subs x N 0/1 matrix; masks: list of boolean arrays (True = held out)."""
    nsub, N = Y.shape
    k = Y.sum(1)
    LF = {b: cb.cp_lower(k, N, DELTA * 2.0 ** -b) for b in BITS}
    LFkl = {b: cb.kl_inv_lower(k / N, cb.maurer_c(N, DELTA, b)) for b in BITS}
    rows = []
    for r, m in enumerate(masks):
        n = int(m.sum()); kh = Y[:, m].sum(1)
        LH = cb.cp_lower(kh, n, DELTA)
        LHkl = cb.kl_inv_lower(kh / n, cb.maurer_c(n, DELTA, 0))
        row = dict(partition=r, n_holdout=n, n_subs=nsub,
                   median_LH=float(np.median(LH)),
                   frac_holdout_easier=float(np.mean(kh / n > k / N)),
                   median_holdout_minus_full_pp=float(100 * np.median(kh / n - k / N)))
        for b in BITS:
            row[f"median_LF_b{b}"] = float(np.median(LF[b]))
            row[f"frac_full_gt_holdout_cp_b{b}"] = float(np.mean(LF[b] > LH))
            row[f"frac_full_gt_holdout_kl_b{b}"] = float(np.mean(LFkl[b] > LHkl))
        rows.append(row)
    return rows


all_rows = []
rngs = dict(zip(["verified", "lite", "multilingual"], np.random.default_rng(SEED).spawn(3)))
for sp in ["verified", "lite", "multilingual"]:
    t = T[T.split == sp]
    subs = sorted(set(ok[ok.split == sp].submission) & set(t.submission))
    W = t.pivot(index="submission", columns="instance_id", values="resolved").loc[subs]
    Y = W.values.astype(int); N = Y.shape[1]
    # random partitions
    masks = []
    for _ in range(R):
        m = np.zeros(N, bool); m[rngs[sp].permutation(N)[: N // 2]] = True; masks.append(m)
    for row in analyse(Y, masks):
        all_rows.append(dict(split=sp, kind="random", **row))
    # the single SHA-256 partition
    sha = np.array([int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2 == 1 for s in W.columns])
    for row in analyse(Y, [sha]):
        all_rows.append(dict(split=sp, kind="sha256", **row))

D = pd.DataFrame(all_rows)
D.to_csv("holdout_random_splits.csv", index=False)
num = [c for c in D.columns if c not in ("split", "kind", "partition")]
summ = []
for (sp, kind), g in D.groupby(["split", "kind"], sort=False):
    for c in num:
        x = g[c].values
        summ.append(dict(split=sp, kind=kind, stat=c, mean=float(x.mean()),
                         mc_se=float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan,
                         q025=float(np.quantile(x, 0.025)), q975=float(np.quantile(x, 0.975)),
                         n_partitions=len(x)))
pd.DataFrame(summ).to_csv("holdout_random_summary.csv", index=False)
print("done", D.groupby(["split", "kind"]).size().to_dict())
