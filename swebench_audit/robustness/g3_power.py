"""G3 feasibility (GPU_RUNS.md): can a pre-registered small scaffold search with an open coding agent obtain a
repository-level product certificate on SWE-bench Multilingual? CPU only; no agent is run.

Product certificate (Thm B / theory/src/certlib_v2.product_certifies): certify Delta_env > 0 iff
    sum_j log2(1 + D_j) >= b + log2(1/delta),
D_j in [-1, 1] the per-repository mean paired difference (selected configuration minus default), b = log2 K.

(1) Required gains. Exact requirement for a constant per-repository gain eps over n = 41 repositories, and Monte Carlo power
    for an instance-level model with the real repository sizes (300 instances in 41 repositories): each instance is a
    win (selected solves, default fails) w.p. p10, a loss w.p. p01, otherwise concordant, independently.
(2) Calibration on public data: the 14 public Multilingual submissions (swebench_tidy.parquet). For every ordered pair
    (newer or better system vs another), the product capacity sum_j log2(1 + D_j), compared with what b = 2-4 bits needs.

    python robustness/g3_power.py      (from swebench_audit/)   ->  results/robustness/g3_power_*.csv, g3_power_summary.json
"""
import json, math, os, itertools
import numpy as np, pandas as pd

DELTA = 0.05
OUT = "results/robustness"


def capacity(D):
    D = np.asarray(D, float)
    with np.errstate(divide="ignore"):
        return np.log2(1 + D).sum(-1)


def main():
    os.makedirs(OUT, exist_ok=True)
    inst = pd.read_csv("data/hf_multilingual_instances.csv")
    sizes = inst.groupby("repo").size().values
    n, N = len(sizes), int(sizes.sum())
    need = {b: b + math.log2(1 / DELTA) for b in (0, 2, 3, 4)}
    # (1a) constant per-repository gain
    const = [dict(bits=b, n_repos=n, eps_required=2 ** (need[b] / n) - 1) for b in need]
    # (1b) Monte Carlo power under the instance-level model
    rng = np.random.default_rng(20261207)
    R = 20000
    rows = []
    for p01 in (0.0, 0.01, 0.02, 0.04):
        for p10 in np.round(np.arange(0.02, 0.62, 0.02), 2):
            if p10 + p01 > 1: continue
            u = [rng.random((R, m)) for m in sizes]
            D = np.stack([((x < p10).sum(1) - ((x >= p10) & (x < p10 + p01)).sum(1)) / x.shape[1] for x in u], 1)
            cap = capacity(D)
            for b in (2, 3, 4):
                rows.append(dict(p10=p10, p01=p01, bits=b, power=float((cap >= need[b]).mean()),
                                 mean_gain=p10 - p01, net_wins_expected=(p10 - p01) * N))
    P = pd.DataFrame(rows); P.to_csv(f"{OUT}/g3_power_mc.csv", index=False)
    req = []
    for (p01, b), g in P.groupby(["p01", "bits"]):
        ok = g[g.power >= 0.8]
        req.append(dict(p01=p01, bits=b, p10_for_power_0_8=float(ok.p10.min()) if len(ok) else None,
                        p10_for_power_0_5=float(g[g.power >= 0.5].p10.min()) if (g.power >= 0.5).any() else None))
    # (2) calibration on the public Multilingual board
    tidy = pd.read_parquet("data/swebench_tidy.parquet")
    ml = tidy[tidy.split.str.lower().str.startswith("multi")].assign(resolved=lambda d: d.resolved.astype(int))
    cal = []
    if len(ml):
        idcol = "instance_id" if "instance_id" in ml.columns else [c for c in ml.columns if "instance" in c][0]
        subcol = "submission" if "submission" in ml.columns else [c for c in ml.columns if c in ("system", "dir", "directory", "name")][0]
        rescol = "resolved" if "resolved" in ml.columns else [c for c in ml.columns if "resol" in c][0]
        repo = inst.set_index("instance_id").repo
        W = ml.pivot_table(index=idcol, columns=subcol, values=rescol, aggfunc="max").fillna(0).astype(int)
        W = W.loc[W.index.isin(repo.index)]
        rp = repo.loc[W.index].values
        subs = list(W.columns)
        for a, b in itertools.permutations(subs, 2):
            d = (W[a] - W[b]).groupby(rp).mean()
            cap = float(capacity(d.values))
            cal.append(dict(system=a, baseline=b, resolve_system=float(W[a].mean()), resolve_baseline=float(W[b].mean()),
                            n10=int(((W[a] == 1) & (W[b] == 0)).sum()), n01=int(((W[a] == 0) & (W[b] == 1)).sum()),
                            repos_with_loss=int((d < 0).sum()), repos_D_minus1=int((d <= -1).sum()),
                            capacity_bits=cap, certifies_b4=bool(cap >= need[4]), certifies_b2=bool(cap >= need[2])))
    Cl = pd.DataFrame(cal)
    if len(Cl): Cl.sort_values("capacity_bits", ascending=False).to_csv(f"{OUT}/g3_power_public_pairs.csv", index=False)
    summ = {"n_repos": n, "n_instances": N, "repo_size_min_median_max": [int(sizes.min()), float(np.median(sizes)), int(sizes.max())],
            "required_capacity_bits": need, "constant_gain_required": const, "instance_model_required_p10": req,
            "public_pairs": int(len(Cl)),
            "public_pairs_certifying_b4": int(Cl.certifies_b4.sum()) if len(Cl) else None,
            "public_pairs_certifying_b2": int(Cl.certifies_b2.sum()) if len(Cl) else None,
            "public_max_capacity_bits": float(Cl.capacity_bits.max()) if len(Cl) else None,
            "public_best_pair": Cl.sort_values("capacity_bits").iloc[-1][["system", "baseline", "n10", "n01", "capacity_bits"]].to_dict() if len(Cl) else None}
    json.dump(summ, open(f"{OUT}/g3_power_summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
