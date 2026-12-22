"""Repository-level record jumps under a Gaussian random-effects model (added 15 Dec 2026).

The distribution-free repository-level analysis weights the 12 Verified repositories equally (flask has 1 task, django
231). Here small repositories are down-weighted by their sampling variance, as in a random-effects meta-analysis:
D_j ~ N(mu, tau^2 + v_j), v_j = s_j^2 / m_j, where s_j^2 is the within-repository variance of the paired task
differences (pooled over all repositories of the split when m_j < 5). mu, the mean of the random-effects
distribution, is estimated by DerSimonian-Laird with the Hartung-Knapp-Sidik-Jonkman t interval on k-1 degrees of
freedom; a jump is certified at b bits if the one-sided lower bound at level delta 2^-b is positive. This is a
parametric model (normal random effects), not a certificate over Model C.
Also reported: Kish's effective number of repositories (sum m_j)^2 / sum m_j^2 for task-proportional weights.

Run from swebench_audit/data:  python ../robustness/random_effects.py
Outputs: ../results/robustness/random_effects_jumps.csv, random_effects_summary.md
"""
import os
import numpy as np, pandas as pd
from scipy import stats

DELTA = 0.05
BITS = [0, 8, 16]
OUT = "../results/robustness"


def hksj_lower(D, v, alpha):
    k = len(D)
    w = 1 / v
    mu_f = (w * D).sum() / w.sum()
    Q = (w * (D - mu_f) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + tau2)
    mu = (ws * D).sum() / ws.sum()
    q = (ws * (D - mu) ** 2).sum() / (k - 1)
    se = np.sqrt(max(q, 1e-12) / ws.sum())
    return mu, tau2, mu - stats.t.ppf(1 - alpha, k - 1) * se


def main():
    T = pd.read_parquet("swebench_tidy.parquet")
    J = pd.read_csv("../results/cert_sota_jumps.csv")
    J = J[(J.bits == 0) & (J.board == "all")]
    rows, summ = [], []
    for sp, g in J.groupby("split"):
        Ts = T[T.split == sp]
        m = Ts.groupby("repo").instance_id.nunique()
        kish = m.sum() ** 2 / (m ** 2).sum()
        Y = Ts.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="first").astype(float)
        repo = Ts.drop_duplicates("instance_id").set_index("instance_id").repo
        for _, r in g.iterrows():
            d = (Y[r.new] - Y[r.prev]).astype(float)
            df = pd.DataFrame(dict(d=d, repo=repo.reindex(d.index)))
            s2_pool = float(((df.groupby("repo").d.count() - 1) * df.groupby("repo").d.var(ddof=1)).sum()
                            / (len(df) - df.repo.nunique()))
            G = df.groupby("repo").d.agg(["mean", "var", "count"])
            s2 = np.where((G["count"] >= 5) & (G["var"] > 0), G["var"], s2_pool)
            s2 = np.maximum(s2, 1e-4)
            D = G["mean"].values; v = s2 / G["count"].values
            row = dict(split=sp, new=r.new, prev=r.prev, n_repo=len(D), kish_n=kish, mean_D=D.mean())
            for b in BITS:
                mu, tau2, lo = hksj_lower(D, v, DELTA * 2.0 ** -b)
                row.update({"mu_re": mu, "tau2": tau2, f"L_re_b{b}": lo, f"cert_re_b{b}": bool(lo > 0)})
            rows.append(row)
        R = pd.DataFrame([x for x in rows if x["split"] == sp])
        summ.append(dict(split=sp, n_repo=len(m), kish_n=round(kish, 2), jumps=len(R),
                         **{f"certified_b{b}": int(R[f"cert_re_b{b}"].sum()) for b in BITS},
                         median_tau2=round(R.tau2.median(), 4)))
    R = pd.DataFrame(rows); S = pd.DataFrame(summ)
    os.makedirs(OUT, exist_ok=True)
    R.to_csv(f"{OUT}/random_effects_jumps.csv", index=False)
    with open(f"{OUT}/random_effects_summary.md", "w") as f:
        f.write("# Record jumps under a normal random-effects model (DerSimonian-Laird, HKSJ interval)\n\n")
        f.write(S.to_string(index=False) + "\n")
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
