"""Plug-in number of repositories for a repository-level certificate (Thm. hetero): n ~ (b + log2 20) / kappa with
kappa = max_{lambda in [0,1]} mean_j log2(1 + lambda D_j) over the observed repositories. Optimistic (plug-in). Run from swebench_audit/."""
import math, sys, numpy as np, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "robustness")
from records_per_date import records
T = pd.read_parquet("data/swebench_tidy.parquet"); T = T[T.split == "verified"]
Y = T.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="first").astype(float)
rp = T.drop_duplicates("instance_id").set_index("instance_id").repo.reindex(Y.index); Z = Y.groupby(rp).mean(); r = records(Y.mean(), False)
L = np.linspace(0, 1, 1001)[:, None]
def kappa(D):
    with np.errstate(divide="ignore"): v = np.log2(1 + L * D[None]).mean(1)
    k = int(np.argmax(v)); return v[k], L[k, 0]
need = lambda k, b: math.ceil((b + math.log2(20)) / k) if k > 0 else np.inf
k, l = kappa((Z[r[-1]] - Z[r[0]]).values); print("first to last kappa %.3f stake %.2f" % (k, l), {b: need(k, b) for b in (0, 8, 15.0077)})
A = pd.DataFrame([dict(frm=a, to=b, env_gain=(Z[b] - Z[a]).mean(), kappa=kappa((Z[b] - Z[a]).values)[0], stake=kappa((Z[b] - Z[a]).values)[1]) for a, b in zip(r[:-1], r[1:])])
for b in (0, 8, 15.0077): A[f"n_{round(b)}"] = [need(x, b) for x in A.kappa]
A.to_csv("results/robustness/repos_needed.csv", index=False); print(A.round(3).to_string()); print(A[["n_0", "n_8", "n_15"]].replace(np.inf, 1e9).quantile([0, .25, .5, .75]))
