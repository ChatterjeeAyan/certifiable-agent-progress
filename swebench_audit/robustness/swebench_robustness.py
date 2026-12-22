"""SWE-bench Verified robustness of the record-jump audit (sensitivity variants + random-subset control)
and the Multilingual repository count.
Inputs (in ./src): subs.csv (=swebench_submissions.csv), tidy.parquet (=swebench_tidy.parquet),
outcomes_raw.parquet (from build_swebench_data.py on github.com/SWE-bench/experiments @ 40f164d5),
hf_multilingual_instances.csv (HF SWE-bench/SWE-bench_Multilingual test split: instance_id, repo).
Outputs: robustness.csv, robustness_jumps_detail.csv, robustness_table.tex.
Run from the workspace root:  python swebench_robustness.py"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath("src")); os.chdir("src")
import certbounds as cb, robust_lib as rl

S = pd.read_csv("subs.csv", parse_dates=["date"])
T = pd.read_parquet("tidy.parquet").sort_values(["split", "submission", "instance_id"])
O = pd.read_parquet("outcomes_raw.parquet")
V = S[S.split == "verified"].copy(); V["is_mini"] = V.agent.fillna("").str.lower().eq("mini-swe-agent")
Tv = T[T.split == "verified"]; inst = np.sort(Tv.instance_id.unique())
Y = {k: g.resolved.values.astype(int) for k, g in Tv.groupby("submission")}
M = {k: g.groupby("repo").resolved.mean().sort_index().values for k, g in Tv.groupby("submission")}
Ov = O[O.split == "verified"]
for s in V.loc[V.status == "inconsistent_with_metadata", "submission"]:
    o = Ov[Ov.submission == s].set_index("instance_id").reindex(inst); assert o.resolved.notna().all()
    Y[s] = o.resolved.values.astype(int)
    M[s] = pd.Series(o.resolved.values.astype(float), index=[rl.repo_of(i) for i in inst]).groupby(level=0).mean().sort_index().values

ok = V[V.status == "ok"].copy(); ok["k"] = ok.n_resolved.astype(int); ok["has_pi"] = True
A_ = V[V.status != "no_per_instance_data"].copy(); A_["k"] = A_.n_resolved.astype(int); A_["has_pi"] = True
B_ = V.copy(); bad = B_.status != "ok"
B_["k"] = np.where(bad, np.round(B_.reported_resolved * 5), B_.n_resolved).astype(int); B_["has_pi"] = ~bad
att = ok.attempts.astype(str); chk = ok.checked.astype(str).str.lower().str.startswith("true")
variants = [("Verified, all", "Baseline: parsed, consistent (paper)", ok, True),
            ("Verified, all", "+2 metadata-inconsistent, per-instance files as filed", A_, True),
            ("Verified, all", "+all 9 excluded at reported rate (any joint outcome table)", B_, False),
            ("Verified, all", "Single-attempt only", ok[att.eq("1")], True),
            ("Verified, all", "Multi-attempt only (2, 2+)", ok[att.isin(["2", "2+"])], True),
            ("Verified, all", "Checked = true", ok[chk], True),
            ("Verified, all", "Not checked (false/missing)", ok[~chk], True),
            ("Verified, all", "Open-weight model and open scaffold", ok[(ok.os_model == True) & (ok.os_system == True)], True),
            ("Verified, all", "Open scaffold (any model)", ok[ok.os_system == True], True)]
variants += [("Verified, mini-SWE-agent", n.replace(" (paper)", "").replace("Baseline: parsed, consistent", "Baseline (paper)"), d[d.is_mini], c)
             for (_, n, d, c) in variants[:3]]
rows, det = [], []
for board, name, sub, chain in variants:
    J = rl.analyse_board(sub, Y, M)
    det.append(J.assign(board=board, variant=name))
    d = dict(board=board, variant=name, n_subs=len(sub), n_jumps=len(J))
    for b in rl.BITS:
        d[f"task_cp_b{b}_lo"] = int((J[f"cp_lo_b{b}"] > 0).sum()); d[f"task_cp_b{b}_hi"] = int((J[f"cp_hi_b{b}"] > 0).sum())
    for b in rl.BITS:
        d[f"task_bet_b{b}"] = int((J[f"bet_b{b}"] > 0).sum())   # imputed jumps have NaN -> not counted
    d["env_any_b0"] = int((J.env_b0 > 0).sum()); d["env_evaluable_jumps"] = int(J.env_b0.notna().sum())
    d["median_jump_pp"] = round(float(100 * (J.new_rate - J.prev_rate).median()), 2)
    for b in rl.BITS:
        d[f"chain_b{b}"] = rl.greedy_chain(sub, Y, b) if chain else np.nan
    rows.append(d); print(d, flush=True)

# random-subset control (size of the single-attempt subset)
okS = ok.sort_values(["date", "submission"]).reset_index(drop=True)
Ym = np.stack([Y[s] for s in okS.submission]).astype(np.int32); kk = Ym.sum(1)
n10 = Ym @ (1 - Ym).T; LB = {b: cb.cp_lower(n10, 500, 0.05 * 2.0 ** -b / 2) - cb.cp_upper(n10.T, 500, 0.05 * 2.0 ** -b / 2) for b in rl.BITS}
def cc(idx):
    idx = np.sort(idx); best = idx[0]; nj = 0; c = [0, 0, 0]
    for i in idx[1:]:
        if kk[i] > kk[best]:
            nj += 1; c = [c[q] + (LB[b][i, best] > 0) for q, b in enumerate(rl.BITS)]; best = i
    return [nj] + c
m_sa = int(att.eq("1").sum()); rng = np.random.default_rng(20261203)
sims = np.array([cc(rng.choice(len(okS), m_sa, replace=False)) for _ in range(5000)])
nj = sims[:, 0]; frac0 = sims[:, 1] / np.maximum(nj, 1)
ctl = dict(board="Verified, all", variant=f"Control: random {m_sa}-submission subsets (5000 draws), mean [95% range]", n_subs=m_sa,
           n_jumps=f"{nj.mean():.1f} [{np.percentile(nj, 2.5):.0f}-{np.percentile(nj, 97.5):.0f}]",
           note=(f"P(>=5 certifiable at b=0)={(sims[:, 1] >= 5).mean():.3f}; P(>=4 at b=8)={(sims[:, 2] >= 4).mean():.4f}; "
                 f"P(>=1 at b=16)={(sims[:, 3] >= 1).mean():.3f}; P(fraction at b=0 >= 5/12)={(frac0 >= 5 / 12).mean():.4f}; "
                 f"P(n_jumps<=12)={(nj <= 12).mean():.4f}"))
for q, b in enumerate(rl.BITS, 1):
    ctl[f"task_cp_b{b}_lo"] = ctl[f"task_cp_b{b}_hi"] = f"{sims[:, q].mean():.2f} [{np.percentile(sims[:, q], 2.5):.0f}-{np.percentile(sims[:, q], 97.5):.0f}]"
R = pd.concat([pd.DataFrame(rows), pd.DataFrame([ctl])], ignore_index=True)
R.to_csv("../robustness.csv", index=False); pd.concat(det).to_csv("../robustness_jumps_detail.csv", index=False)
print(ctl)

# certified chain under imputation (excluded directories at reported counts): can any enter the chain?
def chain_imputation(base, exc, bits):
    base = base.sort_values(["date", "submission"]).reset_index(drop=True)
    out = []
    cur = base.loc[0]; hist = [(cur.date, cur.submission, cur.submission, cur.k)]
    for _, s in base.iloc[1:].iterrows():
        if s.k > cur.k and rl.task_lb(Y[s.submission], Y[cur.submission], bits) > 0: cur = s
        hist.append((s.date, s.submission, cur.submission, cur.k))
    H = pd.DataFrame(hist, columns=["date", "sub", "leader", "lk"])
    for _, e in exc.iterrows():
        prior = H[(H.date < e.date) | ((H.date == e.date) & (H["sub"] < e.submission))]
        if not len(prior): continue
        L = prior.iloc[-1]
        if e.k > L.lk:
            lo, hi = rl.imputed_range(int(e.k), int(L.lk), 500, bits)
            out.append(dict(bits=bits, excluded=e.submission, k=e.k, leader=L.leader, leader_k=L.lk, lb_lo=lo, lb_hi=hi))
    return out
exc = B_[~B_.has_pi]; ci = []
for b in rl.BITS:
    ci += [dict(board="all", **r) for r in chain_imputation(ok, exc, b)]
    ci += [dict(board="mini", **r) for r in chain_imputation(ok[ok.is_mini], exc[exc.is_mini], b)]
CI = pd.DataFrame(ci); CI.to_csv("../chain_imputation_check.csv", index=False); print(CI.round(4).to_string())
R = pd.read_csv("../robustness.csv")
i = R.index[(R.board == "Verified, all") & R.variant.str.startswith("+all 9")][0]
if (CI[CI.board == "all"].lb_hi <= 0).all():
    R.loc[i, ["chain_b0", "chain_b8", "chain_b16"]] = R.loc[0, ["chain_b0", "chain_b8", "chain_b16"]].values
    R.loc[i, "note"] = "No excluded submission is a record; any excluded submission exceeding the then-current certified leader has a non-positive paired CP bound for every consistent joint table (chain_imputation_check.csv), so the chain equals the baseline."
j = R.index[(R.board == "Verified, mini-SWE-agent") & R.variant.str.startswith("+all 9")][0]
R.loc[j, "note"] = "2 of 7 jumps involve the imputed Claude 3.7 Sonnet (reported 52.8%); bet/env counted on the other 5. Chain not determined (see chain_imputation_check.csv)."
R.to_csv("../robustness.csv", index=False)

# Multilingual repository count
Om = O[O.split == "multilingual"]; ids = pd.Series(Om.instance_id.unique())
good = ids[ids.str.match(r"^[^_]+__.+-\d+$")]
hf = pd.read_csv("hf_multilingual_instances.csv")
print("multilingual: keys", len(ids), "well-formed", len(good), "repos(parsed)", good.map(rl.repo_of).nunique(),
      "| HF rows", len(hf), "HF repos", hf.repo.nunique(), "id sets equal", set(hf.instance_id) == set(good),
      "| malformed:", ids[~ids.isin(good)].tolist())
