"""Estimate intra-repository correlation (ICC) and the environment-level design effect on SWE-bench Verified
from per-task outcomes (swebench_tidy.parquet). One-way ANOVA estimator with unequal cluster sizes.
Writes sim_v2_out/swebench_icc.csv (per submission) and swebench_icc_summary.csv."""
import numpy as np, pandas as pd, sys
src = sys.argv[1]
sw = pd.read_parquet(src)
v = sw[sw.split == "verified"].copy()
v["y"] = v.resolved.astype(float)

def icc(df, col="y"):
    g = df.groupby("repo")[col]
    mj = g.size().values; yb = g.mean().values; N = mj.sum(); n = len(mj)
    ybar = df[col].mean()
    ssb = (mj * (yb - ybar) ** 2).sum(); ssw = ((df[col] - df.groupby("repo")[col].transform("mean")) ** 2).sum()
    msb = ssb / (n - 1); msw = ssw / (N - n)
    m0 = (N - (mj ** 2).sum() / N) / (n - 1)
    tau2 = max((msb - msw) / m0, 0.0); s2w = msw
    rho = tau2 / (tau2 + s2w) if tau2 + s2w > 0 else np.nan
    var_zbar = ((tau2 + s2w / mj).sum()) / n ** 2          # unweighted cluster mean (mu_env estimator)
    var_iid = (tau2 + s2w) / N                              # iid-task variance of the pooled mean
    var_task = s2w / N                                      # conditional (within) variance of the pooled mean (mu_task)
    return dict(n=n, N=N, m0=m0, ybar=ybar, tau2=tau2, s2w=s2w, rho=rho,
                deff_env=var_zbar / var_iid if var_iid > 0 else np.nan,
                deff_task=var_task / var_iid if var_iid > 0 else np.nan)

rows = []
for s, df in v.groupby("submission"):
    if len(df) != 500: continue
    r = icc(df); r["submission"] = s; rows.append(r)
res = pd.DataFrame(rows)
res = res[(res.ybar > 0.02) & (res.ybar < 0.98)]
res.to_csv("sim_v2_out/swebench_icc.csv", index=False)
q = res[["rho", "deff_env", "deff_task", "ybar"]].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).T
q["n_submissions"] = len(res)
q.to_csv("sim_v2_out/swebench_icc_summary.csv")
print(q.round(3).to_string()); print(res.iloc[0][["n", "N", "m0"]].to_dict())
