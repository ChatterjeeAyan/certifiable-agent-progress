"""Certify searched scaffolds: Occam (LLM prior) vs uniform prior vs 50/50 holdout vs bound-minimizing
selection, at task level (N tasks) and cluster level (n scenes). Reads data/*.jsonl, writes results/*.csv."""
import json, math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import bounds as B

DELTA = 0.05

def load(data="data", model=None):
    sc = pd.DataFrame([json.loads(l) for l in open(f"{data}/scaffolds.jsonl")])
    ep = pd.DataFrame([json.loads(l) for l in open(f"{data}/episodes.jsonl")]).drop(columns=["transcript"], errors="ignore")
    if model: ep = ep[ep.model == model]; sc = sc[sc.model == model]
    ep = ep.drop_duplicates(["scaffold_id", "task_id"], keep="first")
    splits = json.load(open(f"{data}/splits.json"))
    pool = json.load(open(f"{data}/task_pool.json"))
    return sc, ep, splits, pool

def matrices(sc, ep, pool):
    tasks = [t["task_id"] for t in pool]
    X = ep.pivot(index="scaffold_id", columns="task_id", values="success").reindex(columns=tasks)
    complete = X.notna().all(axis=1)
    X = X[complete].astype(float)
    scene_of = {t["task_id"]: t["scene"] for t in pool}
    scenes = sorted(set(scene_of.values()))
    C = X.T.groupby(lambda t: scene_of[t]).mean().T.reindex(columns=scenes)  # cluster means
    return X, C

def lb_occam(v, bits): return B.occam_lower(v, DELTA, bits)

def certify_all(sc, X, C, splits, baseline="h000_baseline"):
    sc = sc.set_index("scaffold_id").loc[X.index]
    K_all = len(X); r1 = sc.index[sc["round"] <= 1]; K_r1 = len(r1)
    bits = sc["bits"].astype(float)
    rows = []
    for level, M in (("task", X), ("cluster", C)):
        n = M.shape[1]
        phat = M.mean(axis=1)
        x0 = M.loc[baseline].values
        if level == "task":
            A = [t for t in M.columns if splits[t]["task_split"] == "A"]; Bc = [t for t in M.columns if splits[t]["task_split"] == "B"]
        else:
            scene_split = {}
            for t, s in splits.items(): pass
            # scene split: a scene is in A if its tasks are in scene_split A
            A, Bc = [], []
            for s in M.columns:
                sp = {v["scene_split"] for k, v in splits.items() if k.startswith(f"s{int(s):03d}_")}
                (A if sp == {"A"} else Bc).append(s)
        def eb(v, b): return B.emp_bernstein_lower(v, DELTA, b)
        def add(method, h, lb, gain_lb, valid, note, n_used, lb_eb=np.nan, gain_eb=np.nan, ub=np.nan):
            rows.append(dict(level=level, method=method, selected=h, n_units=n_used, emp_success=float(phat[h]),
                             emp_gain=float(phat[h] - phat[baseline]), bits=float(bits[h]), bits_charged=ub, certified_success=lb,
                             certified_gain=gain_lb, certified_success_eb=lb_eb, certified_gain_eb=gain_eb,
                             valid=valid, note=note))
        # fixed-in-advance references
        for h in [baseline, "h001_human"]:
            if h in M.index:
                v = M.loc[h].values
                add(f"fixed_in_advance:{h}", h, lb_occam(v, 0), (B.paired_gain_lower_split(v, x0, DELTA, 0) if h != baseline else np.nan), True,
                    "declared before data; no selection cost", n, eb(v, 0), (B.paired_gain_lower_eb(v, x0, DELTA, 0) if h != baseline else np.nan), ub=0.0)
        h_emp = phat.idxmax()
        v = M.loc[h_emp].values
        add("naive_no_correction", h_emp, lb_occam(v, 0), B.paired_gain_lower_split(v, x0, DELTA, 0), False,
            "empirical-best treated as fixed: INVALID (ignores selection)", n, eb(v, 0), B.paired_gain_lower_eb(v, x0, DELTA, 0), ub=0.0)
        add("occam_llm_prior(empirical-best)", h_emp, lb_occam(v, bits[h_emp]), B.paired_gain_lower_split(v, x0, DELTA, bits[h_emp]), True,
            "b(h) = -log2 p_LM(scaffold | fixed meta-prompt)", n, eb(v, bits[h_emp]), B.paired_gain_lower_eb(v, x0, DELTA, bits[h_emp]), ub=float(bits[h_emp]))
        add("uniform_prior_all_K(empirical-best)", h_emp, lb_occam(v, math.log2(K_all)), B.paired_gain_lower_split(v, x0, DELTA, math.log2(K_all)), False,
            f"log2 K={math.log2(K_all):.2f} bits; list is data-dependent after round 1, so not a valid prior", n,
            eb(v, math.log2(K_all)), B.paired_gain_lower_eb(v, x0, DELTA, math.log2(K_all)), ub=math.log2(K_all))
        h_r1 = phat[r1].idxmax(); v1 = M.loc[h_r1].values
        add("uniform_prior_round1(empirical-best)", h_r1, lb_occam(v1, math.log2(K_r1)), B.paired_gain_lower_split(v1, x0, DELTA, math.log2(K_r1)), True,
            f"select among the {K_r1} candidates fixed before any evaluation; log2 K={math.log2(K_r1):.2f} bits", n,
            eb(v1, math.log2(K_r1)), B.paired_gain_lower_eb(v1, x0, DELTA, math.log2(K_r1)), ub=math.log2(K_r1))
        lbs = {h: lb_occam(M.loc[h].values, bits[h]) for h in M.index}
        h_bm = max(lbs, key=lbs.get); vb = M.loc[h_bm].values
        add("bound_minimizing(llm_prior)", h_bm, lbs[h_bm], B.paired_gain_lower_split(vb, x0, DELTA, bits[h_bm]), True,
            "argmax_h of the Occam lower bound", n, eb(vb, bits[h_bm]), B.paired_gain_lower_eb(vb, x0, DELTA, bits[h_bm]), ub=float(bits[h_bm]))
        gl = {h: B.paired_gain_lower_split(M.loc[h].values, x0, DELTA, bits[h]) for h in M.index if h != baseline}
        h_gm = max(gl, key=gl.get)
        add("gain_bound_maximizing(llm_prior)", h_gm, lbs[h_gm], gl[h_gm], True, "argmax_h of the paired-gain lower bound", n,
            eb(M.loc[h_gm].values, bits[h_gm]), B.paired_gain_lower_eb(M.loc[h_gm].values, x0, DELTA, bits[h_gm]), ub=float(bits[h_gm]))
        # sample-index prior: data-independent stream (declared list, then round-1 LLM samples in order);
        # pi(i) = 1/(i(i+1)) -> bits log2(i(i+1)); round-2 candidates are not in the stream.
        stream = [h for h in sc.sort_values("scaffold_id").index if int(sc.loc[h, "round"]) <= 1]
        ibits = {h: math.log2((i + 1) * (i + 2)) for i, h in enumerate(stream)}
        lbi = {h: lb_occam(M.loc[h].values, ibits[h]) for h in stream}
        h_ix = max(lbi, key=lbi.get)
        add("sample_index_prior(bound-max)", h_ix, lbi[h_ix], B.paired_gain_lower_split(M.loc[h_ix].values, x0, DELTA, ibits[h_ix]), True,
            f"pi(i)=1/(i(i+1)) over data-independent sample stream; b={ibits[h_ix]:.2f} bits", n,
            eb(M.loc[h_ix].values, ibits[h_ix]), B.paired_gain_lower_eb(M.loc[h_ix].values, x0, DELTA, ibits[h_ix]), ub=ibits[h_ix])
        # mixture prior 1/2 LLM-likelihood + 1/2 sample-index: b = 1 + min(...)
        mbits = {h: 1 + min(bits[h], ibits.get(h, np.inf)) for h in M.index}
        lbm = {h: lb_occam(M.loc[h].values, mbits[h]) for h in M.index}
        h_mx = max(lbm, key=lbm.get)
        gm = {h: B.paired_gain_lower_split(M.loc[h].values, x0, DELTA, mbits[h]) for h in M.index if h != baseline}
        h_gx = max(gm, key=gm.get)
        add("mixture_prior(bound-max)", h_mx, lbm[h_mx], B.paired_gain_lower_split(M.loc[h_mx].values, x0, DELTA, mbits[h_mx]), True,
            "pi = 1/2 LLM-likelihood + 1/2 sample-index; argmax of certified success", n,
            eb(M.loc[h_mx].values, mbits[h_mx]), B.paired_gain_lower_eb(M.loc[h_mx].values, x0, DELTA, mbits[h_mx]), ub=mbits[h_mx])
        add("mixture_prior(gain-bound-max)", h_gx, lbm[h_gx], gm[h_gx], True, "mixture prior; argmax of certified gain", n,
            eb(M.loc[h_gx].values, mbits[h_gx]), B.paired_gain_lower_eb(M.loc[h_gx].values, x0, DELTA, mbits[h_gx]), ub=mbits[h_gx])
        # dev-split hybrid: search feedback used only dev = A_task & A_scene; certify the dev-best scaffold
        # on the non-dev units with a uniform prior over all K (list is independent of non-dev data)
        if level == "task":
            dev = [t for t in M.columns if splits[t]["task_split"] == "A" and splits[t]["scene_split"] == "A"]
            rest = [t for t in M.columns if t not in set(dev)]
        else:
            dev = A; rest = Bc   # dev tasks all lie in A-scenes; B-scenes are untouched by the search
        h_dv = M[dev].mean(axis=1).idxmax(); vR = M.loc[h_dv, rest].values; x0R = M.loc[baseline, rest].values
        kb = math.log2(K_all)
        rows.append(dict(level=level, method="dev_search+uniform_K_on_rest", selected=h_dv, n_units=len(rest),
                         emp_success=float(vR.mean()), emp_gain=float(vR.mean() - x0R.mean()), bits=float(bits[h_dv]), bits_charged=kb,
                         certified_success=lb_occam(vR, kb), certified_gain=B.paired_gain_lower_split(vR, x0R, DELTA, kb),
                         certified_success_eb=eb(vR, kb), certified_gain_eb=B.paired_gain_lower_eb(vR, x0R, DELTA, kb), valid=True,
                         note=f"select on dev ({len(dev)} units) used for round-2 feedback; uniform prior over K={K_all} on the other {len(rest)} units; emp_* on those units"))
        # holdout: select on A by empirical success, certify on B as a fixed hypothesis
        MA, MB = M[A], M[Bc]
        h_ho = MA.mean(axis=1).idxmax(); vB = MB.loc[h_ho].values; x0B = MB.loc[baseline].values
        cp = B.clopper_pearson_lower(int(vB.sum()), len(vB), DELTA) if level == "task" else np.nan
        rows.append(dict(level=level, method="holdout_50_50", selected=h_ho, n_units=len(Bc), emp_success=float(vB.mean()),
                         emp_gain=float(vB.mean() - x0B.mean()), bits=float(bits[h_ho]), bits_charged=0.0, certified_success=lb_occam(vB, 0),
                         certified_gain=B.paired_gain_lower_split(vB, x0B, DELTA, 0),
                         certified_success_eb=eb(vB, 0), certified_gain_eb=B.paired_gain_lower_eb(vB, x0B, DELTA, 0),
                         certified_success_cp=cp, valid=True,
                         note=f"select on split A ({len(A)} units), certify on split B ({len(Bc)} units); emp_* on B"))
    out = pd.DataFrame(rows)
    return out

def add_split_gain(res, X, C, splits, baseline="h000_baseline"):
    """certified_gain_affine_kl: kl-inverse on (d+1)/2 (comparison column); certified_gain is the split-kl bound."""
    vals = []
    for _, r in res.iterrows():
        M = X if r.level == "task" else C
        if r.method.startswith("fixed_in_advance:h000"): vals.append(np.nan); continue
        if r.method == "holdout_50_50":
            units = [t for t in M.columns if (splits[t]["task_split"] == "B" if r.level == "task" else
                     {v["scene_split"] for k, v in splits.items() if k.startswith(f"s{int(t):03d}_")} != {"A"})]
        elif r.method == "dev_search+uniform_K_on_rest":
            if r.level == "task":
                units = [t for t in M.columns if not (splits[t]["task_split"] == "A" and splits[t]["scene_split"] == "A")]
            else:
                units = [t for t in M.columns if {v["scene_split"] for k, v in splits.items() if k.startswith(f"s{int(t):03d}_")} != {"A"}]
        else:
            units = list(M.columns)
        assert len(units) == r.n_units, (r.method, len(units), r.n_units)
        vals.append(B.paired_gain_lower(M.loc[r.selected, units].values, M.loc[baseline, units].values, DELTA, r.bits_charged))
    res = res.copy(); res["certified_gain_affine_kl"] = vals
    return res

def per_scaffold(sc, X, C, baseline="h000_baseline"):
    sc = sc.set_index("scaffold_id").loc[X.index]
    out = []
    for h in X.index:
        v = X.loc[h].values; c = C.loc[h].values; b = float(sc.loc[h, "bits"])
        out.append(dict(scaffold_id=h, round=int(sc.loc[h, "round"]), origin=sc.loc[h, "origin"], bits=b,
                        n_tokens=int(sc.loc[h, "n_tokens"]), reasoning=sc.loc[h, "parsed"]["reasoning"],
                        examples=sc.loc[h, "parsed"]["examples"], n_tasks=len(v), task_success=v.mean(),
                        cluster_success=c.mean(), lb_task_fixed=lb_occam(v, 0), lb_task_llm=lb_occam(v, b),
                        lb_cluster_fixed=lb_occam(c, 0), lb_cluster_llm=lb_occam(c, b),
                        gain_task_emp=v.mean() - X.loc[baseline].values.mean(),
                        gain_lb_task_llm_affine=(B.paired_gain_lower(v, X.loc[baseline].values, DELTA, b) if h != baseline else np.nan),
                        gain_lb_cluster_llm_split=(B.paired_gain_lower_split(c, C.loc[baseline].values, DELTA, b) if h != baseline else np.nan),
                        gain_lb_task_fixed_split=(B.paired_gain_lower_split(v, X.loc[baseline].values, DELTA, 0) if h != baseline else np.nan),
                        gain_lb_task_llm_split=(B.paired_gain_lower_split(v, X.loc[baseline].values, DELTA, b) if h != baseline else np.nan),
                        gain_lb_cluster_fixed_split=(B.paired_gain_lower_split(c, C.loc[baseline].values, DELTA, 0) if h != baseline else np.nan)))
    return pd.DataFrame(out)

if __name__ == "__main__":
    sc, ep, splits, pool = load()
    X, C = matrices(sc, ep, pool)
    os.makedirs("results", exist_ok=True)
    per = per_scaffold(sc, X, C); per.to_csv("results/per_scaffold.csv", index=False)
    res = add_split_gain(certify_all(sc, X, C, splits), X, C, splits); res.to_csv("results/certification_results.csv", index=False)
    pd.set_option("display.width", 250)
    print(per.round(3).to_string()); print(res.drop(columns=["note"]).round(3).to_string())
