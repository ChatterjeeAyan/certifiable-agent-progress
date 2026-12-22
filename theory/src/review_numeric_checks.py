
# review_numeric_checks.py -- independent checks used in internal_review.md
import sys, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "src"); import certlib as C
d = 0.05; out = {}
out["rem_price_env_n12_b0_b8"] = [float(C.lcb(0.6, 12, b, d, "chernoff")) for b in (0, 8)]
out["rem_price_task_N500_b0_b8"] = [float(C.lcb(0.6, 500, b, d, "chernoff")) for b in (0, 8)]
out["rem_forms_N500_b64_pbkl_chern_exact"] = [float(C.lcb(0.6, 500, 64, d, f)) for f in ("pbkl", "chernoff")] + [float(C.lcb(0.6, 500, 64, d, "exact", successes=300))]
out["imposs_bound_n12_n41"] = [n - np.log2(1 / d) for n in (12, 41)]
out["log2_182_and_182x181"] = [np.log2(182), np.log2(182 * 181)]
out["chernoff_paired_allones_n12_b7.67_b7.69"] = [float(C.paired_lcb_kl(1.0, 12, b, d, "chernoff")) for b in (7.67, 7.69)]
out["split_pbkl"] = [float(C.breakeven_bits_closed(N, d, 0.5, "pbkl")) for N in (500, 2000, 1e4)]
out["split_exact"] = [C.breakeven_bits_exact(N, 0.6, d, 0.5) for N in (100, 500, 2000, 10000)]
out["max_xi_over_2sqrtN_N2_20000"] = max(C.xi_maurer(n) / (2 * np.sqrt(n)) for n in range(2, 20001))
# exact CP under Poisson-binomial (Model C conditional on environments)
def pb(ps):
    f = np.array([1.0])
    for p in ps: f = np.convolve(f, [1 - p, p])
    return f
rng = np.random.default_rng(0); worst = 0; N = 500; s = np.arange(N + 1)
for _ in range(400):
    sizes = rng.multinomial(N, rng.dirichlet(np.ones(12) * 0.5)); mus = rng.beta(rng.uniform(.2, 3), rng.uniform(.2, 3), 12)
    ps = np.repeat(mus, sizes); f = pb(ps)
    for a in [d, d * 2**-8, d * 2**-16, d * 2**-64]:
        worst = max(worst, f[stats.binom.sf(s - 1, N, ps.mean()) < a].sum() / a)
out["exactCP_PB_max_fail_over_alpha_1600_instances"] = worst
ps = np.r_[0.051, np.zeros(499)]; f = pb(ps)
out["exactCP_PB_counterexample_fail_prob"] = float(f[stats.binom.sf(s - 1, N, ps.mean()) < d].sum())
# holdout over random splits
T = pd.read_parquet("data/swebench_tidy.parquet"); Tv = T[T.split == "verified"]
X = Tv.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="max").astype(int).values
cp = lambda k, n, a: np.where(k > 0, stats.beta.ppf(a, np.maximum(k, 1e-12), n - k + 1), 0)
full = {b: cp(X.sum(0), 500, d * 2.0**-b) for b in (0, 8, 16)}
rng = np.random.default_rng(1); R = []
for _ in range(500):
    idx = rng.permutation(500)[:250]; h = cp(X[idx].sum(0), 250, d)
    R.append([np.median(h)] + [np.mean(full[b] > h) for b in (0, 8, 16)])
R = np.array(R)
out["holdout_random_splits_median_holdoutCP"] = float(R[:, 0].mean())
out["holdout_random_splits_frac_full_beats_b0_b8_b16"] = R[:, 1:].mean(0).tolist()
H = pd.read_csv("data/cert_holdout.csv"); S = pd.read_csv("data/cert_submissions.csv")
hv = H.merge(S, on=["split", "submission"]); hv = hv[hv.split == "verified"]
out["paper_split_holdout_minus_full_rate_median"] = float((hv.holdout_rate - hv.rate).median())
out["verified_attempt_tags"] = S[S.split == "verified"].attempts.astype(str).value_counts().to_dict()
json.dump(out, open("review_numeric_checks.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
