"""Repository-level sensitivity analysis (added 14 Dec 2026): what would an assumption buy?

The repository-level limit (Prop. 1) is distribution-free over Model C. Its worst case has repositories where the new
system loses everything the old one solved (D_j = -1). Here we assume instead a bounded downside, D_j >= -c for every
repository (c = 1 is the distribution-free case), and recount certifiable record jumps.

Theory (Prop. bounded-downside in the appendix): under D_j >= -c, a top-monotone level-alpha certificate exists only if
alpha >= (c/(1+c))^n, i.e. b <= n log2(1 + 1/c) - log2(1/delta); the product bet with stake 1/c attains it.

Certificates used (both valid under the assumption; each is run at level alpha/2 with alpha = delta 2^-b, so that
"either certifies" has level alpha; changed 16 Dec 2026, earlier versions ran both at alpha):
  bet_c  : predictable plug-in betting lower bound (certbounds.betting_lower) on X_j = (D_j + c)/(1 + c) in [0, 1],
           which has mean <= c/(1+c) under Delta_env <= 0; certified iff the bound on E X exceeds c/(1+c).
  mix_c  : mixture e-value  mean_k prod_j (1 + lam_k D_j),  lam_k = k/(10c), k = 1..10 (each factor >= 0 under the
           assumption); certified iff log2(e) >= b + log2(1/delta).
Also reported: a one-sided t-test on the 12 differences (Gaussian model; not distribution-free).
A jump whose observed min_j D_j < -c contradicts the assumption and is counted as not certified.

Run from swebench_audit/data:  python ../robustness/bounded_downside.py [--pool-small]
Outputs: ../results/robustness/bounded_downside_counts.csv, bounded_downside_jumps.csv, bounded_downside_summary.md
With --pool-small, repositories with fewer than 10 tasks in a split are merged into one environment (Verified: flask,
seaborn and requests, 11 tasks, so n = 10), because the assumption bounds per-repository sample means and a 1-task
repository makes it a statement about single tasks; outputs get the suffix _pooled.
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import certbounds as cb

DELTA = 0.05
CS = [1.0, 0.5, 0.25, 0.1, 0.05]
BITS = [0, 8]
OUT = "../results/robustness"
POOL = "--pool-small" in sys.argv
SUF = "_pooled" if POOL else ""


def limit_bits(n, c, delta=DELTA):
    return n * np.log2(1 + 1 / c) - np.log2(1 / delta)


def mix_bits(D, c):
    lams = np.arange(1, 11) / (10 * c)
    caps = np.array([np.prod(1 + l * D) for l in lams])
    m = caps.mean()
    return np.log2(m) if m > 0 else -np.inf


def main():
    T = pd.read_parquet("swebench_tidy.parquet")
    J = pd.read_csv("../results/cert_sota_jumps.csv")
    J = J[(J.bits == 0) & (J.board == "all")]
    rows, jrows = [], []
    for sp, g in J.groupby("split"):
        Ts = T[T.split == sp]
        if POOL:
            cnt = Ts.groupby("repo").instance_id.nunique() if "instance_id" in Ts else Ts.groupby("repo").size() / Ts.submission.nunique()
            small = set(cnt[cnt < 10].index)
            Ts = Ts.assign(repo=Ts.repo.where(~Ts.repo.isin(small), "small_pooled"))
        Z = Ts.groupby(["submission", "repo"]).resolved.mean().unstack()
        n = Z.shape[1]
        for _, r in g.iterrows():
            D = (Z.loc[r.new] - Z.loc[r.prev]).values.astype(float)
            t_p = stats.ttest_1samp(D, 0.0, alternative="greater").pvalue if D.std() > 0 else 1.0
            jr = dict(split=sp, new=r.new, prev=r.prev, n_repo=n, mean_D=D.mean(), min_D=D.min(),
                      worse=int((D < 0).sum()), t_bits=-np.log2(t_p))
            for c in CS:
                ok = D.min() >= -c - 1e-12
                for b in BITS:
                    a_bits = b + np.log2(2 / DELTA)
                    if ok:
                        X = (D + c) / (1 + c)
                        lb = cb.betting_lower(X, DELTA / 2, b, n_perm=200)
                        L = (1 + c) * lb - c
                        mb = mix_bits(D, c)
                    else:
                        L, mb = np.nan, np.nan
                    jr[f"L_bet_c{c}_b{b}"] = L
                    jr[f"mix_bits_c{c}"] = mb
                    jr[f"cert_c{c}_b{b}"] = bool(ok and (L > 0 or mb >= a_bits))
            for b in BITS:
                jr[f"cert_t_b{b}"] = bool(jr["t_bits"] >= b + np.log2(1 / DELTA))
            jrows.append(jr)
        JD = pd.DataFrame([x for x in jrows if x["split"] == sp])
        for c in CS:
            for b in BITS:
                rows.append(dict(split=sp, n_repo=n, assumption=f"D_j >= -{c}", c=c, bits=b,
                                 limit_bits=round(limit_bits(n, c), 2), jumps=len(JD),
                                 consistent_with_data=int((JD.min_D >= -c - 1e-12).sum()),
                                 certified=int(JD[f"cert_c{c}_b{b}"].sum())))
        for b in BITS:
            rows.append(dict(split=sp, n_repo=n, assumption="Gaussian (t-test)", c=np.nan, bits=b, limit_bits=np.nan,
                             jumps=len(JD), consistent_with_data=np.nan, certified=int(JD[f"cert_t_b{b}"].sum())))
    C = pd.DataFrame(rows); JJ = pd.DataFrame(jrows)
    os.makedirs(OUT, exist_ok=True)
    C.to_csv(f"{OUT}/bounded_downside_counts{SUF}.csv", index=False)
    JJ.to_csv(f"{OUT}/bounded_downside_jumps{SUF}.csv", index=False)
    with open(f"{OUT}/bounded_downside_summary{SUF}.md", "w") as f:
        f.write("# Repository-level record jumps under a bounded-downside assumption\n\n")
        f.write("Certified = betting bound on (D+c)/(1+c) > c/(1+c) at delta/2, or mixture product e-value >= 2^(b+1)/delta; delta = 0.05.\n\n")
        f.write(C.to_string(index=False) + "\n\n")
        v = JJ[JJ.split == "verified"]
        f.write(f"Verified: min_j D_j over the 32 jumps: median {v.min_D.median():.3f}, max {v.min_D.max():.3f}; "
                f"jumps with no repository worse: {(v.worse == 0).sum()}\n")
    print(C.to_string(index=False))
    v = JJ[JJ.split == "verified"]
    print("verified min_D quantiles", v.min_D.quantile([0, .25, .5, .75, 1]).round(3).tolist())


if __name__ == "__main__":
    main()
