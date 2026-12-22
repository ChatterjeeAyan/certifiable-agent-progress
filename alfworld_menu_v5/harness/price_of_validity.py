"""What distribution-free validity costs (exploratory, added 16 Dec 2026 after all runs).

Five environment-level certificates on the same per-environment differences D_j:
  kl, empirical Bernstein, betting (registered for A5), product bet : valid over Model C, no distributional assumption
  cluster t : one-sided t-test on D_1..D_n; assumes approximately normal means
(1) A5: the registered selections at 4 bits on the 72 search scenes.
(2) A5: random subsets of n = 12, 24, 36, 48 scenes; each certificate re-selects its own best of 15 at 4 bits.
(3) SWE-bench Verified: the 32 record steps at b = 0 and 8.
(4) Size of the t-test and of the product bet when the true gain is zero: resampled centred real differences
    (A5: 9 runs; SWE-bench: all pairs of submissions with success within 2 points), and a law with rare total losses.
Run from the repository root:  python alfworld_menu_v5/harness/price_of_validity.py
"""
import json, math, os, sys
from collections import defaultdict
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "swebench_audit/src"); import certbounds as cb
A5 = "alfworld_menu_v5/results"; DELTA = 0.05; rng = np.random.default_rng(20261216)

def tL(D, a):                      # rows = samples
    D = np.atleast_2d(D); n = D.shape[1]; s = D.std(1, ddof=1)
    return D.mean(1) - stats.t.isf(a, n - 1) * s / math.sqrt(n)
def prod_bits(D):
    with np.errstate(divide="ignore"): return np.log2(1 + np.atleast_2d(D)).sum(1)

def kl_low(D, b):                  # Theorem 2 of the paper (Chernoff-kl, ln(1/delta)), mapped to [-1, 1]; the registered A5 analysis used ln(2 sqrt(n)/delta)
    return 2 * float(cb.kl_inv_lower(((np.asarray(D) + 1) / 2).mean(), (b * math.log(2) + math.log(1 / DELTA)) / len(D))[0]) - 1

def load(ag, s):
    S = defaultdict(lambda: defaultdict(list))
    R = [json.loads(l) for l in open(f"{A5}/episodes/{ag}_s{s}.jsonl")]
    for r in R:
        if r["split"] == "search": S[r["config"]][r["scene"]].append(r["success"])
    sc = sorted(S["c00"]); M = {c: np.array([np.mean(S[c][x]) for x in sc]) for c in S}
    cf = sorted(c for c in M if c != "c00"); return cf, np.array([M[c] - M["c00"] for c in cf])

sel = {(r["agent"], r["seed"]): r["selected"] for r in map(json.loads, open(f"{A5}/selections_a5.jsonl"))}
rows, sub, cent = [], [], []
a4 = DELTA / 16; need4 = 4 + math.log2(1 / DELTA)
for ag in ("qwen7b", "qwen14b", "qwen32b"):
    for s in range(3):
        cf, M = load(ag, s); D = M[cf.index(sel[(ag, s)])]; x = (D + 1) / 2
        t = D.mean() / (D.std(ddof=1) / math.sqrt(len(D)))
        rows.append(dict(agent=ag, seed=s, config=sel[(ag, s)], n=len(D), gain=D.mean(),
            L_kl=kl_low(D, 4), L_eb=2 * cb.eb_lower(x, DELTA, 4) - 1, L_bet=2 * cb.betting_lower(x, DELTA, 4) - 1,
            prod_bits=prod_bits(D)[0], t_bits=-stats.t.logsf(t, len(D) - 1) / math.log(2), L_t=tL(D, a4)[0]))
        cent.append(D - D.mean())
        for n in (12, 24, 36, 48, 72):
            R = 2000 if n < 72 else 1; ct = cp = 0
            for _ in range(R):
                ix = rng.choice(72, n, replace=False); E = M[:, ix]
                ct += tL(E, a4).max() > 0; cp += prod_bits(E).max() >= need4
            sub.append(dict(agent=ag, seed=s, n=n, t=ct / R, product=cp / R))
R = pd.DataFrame(rows); print(R.round(3).to_string()); R.to_csv(f"{A5}/price_of_validity_runs.csv", index=False)
print("certified of 9: kl %d eb %d bet %d product %d t %d" % ((R.L_kl > 0).sum(), (R.L_eb > 0).sum(), (R.L_bet > 0).sum(), (R.prod_bits >= need4).sum(), (R.t_bits >= need4).sum()))
S = pd.DataFrame(sub).groupby(["agent", "n"])[["t", "product"]].mean().unstack("n").round(3); print(S.to_string())
pd.DataFrame(sub).to_csv(f"{A5}/price_of_validity_subsets.csv", index=False)

# ---------------- SWE-bench
T = pd.read_parquet("swebench_audit/data/swebench_tidy.parquet"); T = T[T.split == "verified"]
Y = T.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="first").astype(float)
rp = T.drop_duplicates("instance_id").set_index("instance_id").repo.reindex(Y.index); Z = Y.groupby(rp).mean(); rate = Y.mean()
sys.path.insert(0, "swebench_audit/robustness"); from records_per_date import records
r = records(rate, False); DJ = np.array([(Z[b] - Z[a]).values for a, b in zip(r[:-1], r[1:])])
for b in (0, 8):
    a = DELTA * 2.0 ** -b; X = (DJ + 1) / 2
    print("SWE records b", b, "kl", sum(kl_low(x, b) > 0 for x in DJ), "eb", sum(cb.eb_lower(x, DELTA, b) > .5 for x in X),
          "bet", sum(cb.betting_lower(x, DELTA, b) > .5 for x in X), "product", int((prod_bits(DJ) >= b + math.log2(20)).sum()), "t", int((tL(DJ, a) > 0).sum()))
subs = list(Y.columns); P = []
for i in range(len(subs)):
    for j in range(len(subs)):
        if i != j and abs(rate[subs[i]] - rate[subs[j]]) <= .02:
            d = (Z[subs[i]] - Z[subs[j]]).values
            if d.std() > 0: P.append(d - d.mean())
P = np.array(P); print("SWE null pairs", len(P))
# ---------------- size
B = 200000; out = []
def size(pop_list, n, name, reps):
    res = {a: [] for a in (0.05, a4, DELTA / 256)}; res_p = {a: [] for a in res}
    for pop in pop_list:
        X = np.clip(pop, -1, 1)[rng.integers(0, len(pop), (reps, n))]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = X.mean(1) / (X.std(1, ddof=1) / math.sqrt(n)); pb = prod_bits(X)
        t = np.where(np.isnan(t), 0, t)
        for a in res: res[a].append((t > stats.t.isf(a, n - 1)).mean()); res_p[a].append((pb >= -math.log2(a)).mean())
    for a in res: out.append(dict(null=name, n=n, alpha=a, t_mean_ratio=np.mean(res[a]) / a, t_p95_ratio=np.quantile(res[a], .95) / a, t_max_ratio=np.max(res[a]) / a, prod_max_ratio=np.max(res_p[a]) / a))
for n in (12, 72): size(cent, n, "A5 centred", B)
pk = P[rng.choice(len(P), 400, replace=False)]
for n in (12, 41, 72): size(pk, n, "SWE centred pairs", 20000)
for g in (.05, .1, .2):
    q = g / (1 + g)
    for n in (12, 41, 72):
        res = dict(null=f"gain {g} with prob {1-q:.3f}, loss of all with prob {q:.3f}", n=n)
        K = rng.binomial(n, q, 2000000); m = ((n - K) * g - K) / n; v = ((n - K) * (g - m) ** 2 + K * (-1 - m) ** 2) / (n - 1)
        with np.errstate(divide="ignore", invalid="ignore"): t = np.where(v > 0, m / np.sqrt(v / n), np.inf)
        for a in (.05, a4, DELTA / 256): out.append(dict(res, alpha=a, t_mean_ratio=(t > stats.t.isf(a, n - 1)).mean() / a, t_max_ratio=(t > stats.t.isf(a, n - 1)).mean() / a, prod_max_ratio=((K == 0) & (n * math.log2(1 + g) >= -math.log2(a))).mean() / a))
O = pd.DataFrame(out); O.to_csv(f"{A5}/price_of_validity_size.csv", index=False); print(O.round(2).to_string())
