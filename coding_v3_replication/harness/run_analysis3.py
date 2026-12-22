"""v3 analysis (pre-registered quantities first; exploratory ones flagged). Run from v3/ with the conda 'python' env:
    python harness/run_analysis3.py
Inputs: data/episodes_v3_<run>.jsonl, data/freetext_scaffolds_v3_<run>.jsonl, results/selections_v3.jsonl,
        data/lm_bits_7b.jsonl, data/lm_bits_3b.jsonl
Outputs: results/certification_results_v3.csv, results/per_hypothesis_v3.csv, results/fresh_validation_v3.csv,
         results/pooled_seed_v3.csv, results/env_level_v3.csv, results/endpoints_v3.json, data/episodes_v3.parquet
"""
import glob, json, math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "harness")
import certs as C, agent3 as G
from scipy import stats

DELTA = 0.05
B = G.B_STRUCT
CIDS = [c["cid"] for c in G.configs()]
D0 = G.DEFAULT_CID

def bits_map(p):
    d = {}
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l); d[r["id"]] = r["bits"]
    return d
BITS7, BITS3 = bits_map("data/lm_bits_7b.jsonl"), bits_map("data/lm_bits_3b.jsonl")

def label(model):
    return "Coder-1.5B" if "1.5b" in model else ("Coder-3B" if "3b" in model else model)

def load():
    rows = []
    for p in sorted(glob.glob("data/episodes_v3_*.jsonl")):
        rows += [json.loads(l) for l in open(p)]
    ep = pd.DataFrame(rows)
    ep["run"] = ep["model"].str.split(":").str[-1].str.replace(".gguf", "", regex=False) + "_s" + ep["seed"].astype(str)
    ep["model_label"] = ep["model"].map(label)
    return ep

def vec(df, hid, tids):
    d = dict(zip(df.loc[df.hid == hid, "task_id"], df.loc[df.hid == hid, "passed"].astype(int)))
    return np.array([d[t] for t in tids], dtype=int)

def nn(xh, x0):
    return int(((xh == 1) & (x0 == 0)).sum()), int(((xh == 0) & (x0 == 1)).sum())

def mcn(xh, x0, b): return C.mcnemar_gain_lower(xh, x0, DELTA * 2.0 ** (-b))
def dpl(xh, x0, b): return C.disc_pair_lower(xh, x0, DELTA * 2.0 ** (-b))
def skl(xh, x0, b): return C.splitkl_gain_lower(xh, x0, DELTA * 2.0 ** (-b))
def cpl(x, b): return C.cp_lower(int(np.sum(x)), len(x), DELTA * 2.0 ** (-b))

def min_clean_wins(N, n01, b):
    """smallest n10 with McNemar LB > 0 (exploratory helper)."""
    for n10 in range(0, N - n01 + 1):
        xh = np.r_[np.ones(n10), np.zeros(n01), np.zeros(N - n10 - n01)].astype(int)
        x0 = np.r_[np.zeros(n10), np.ones(n01), np.zeros(N - n10 - n01)].astype(int)
        if mcn(xh, x0, b) > 0: return n10
    return None

def fam_diffs(df, hid, tids, fam_col):
    T = df[df.hid == D0].set_index("task_id")[fam_col]
    xh, x0 = vec(df, hid, tids), vec(df, D0, tids)
    s = pd.DataFrame({"f": [T[t] for t in tids], "d": xh - x0})
    return s.groupby("f")["d"].mean().values

def main():
    ep = load(); os.makedirs("results", exist_ok=True)
    ep.drop(columns=["program"]).to_parquet("data/episodes_v3.parquet", index=False)
    sels = {}
    for l in open("results/selections_v3.jsonl"):
        r = json.loads(l); sels[r["run"]] = r       # last write wins (a run is selected exactly once)
    cert, perh, fresh, envr = [], [], [], []
    for run, df_all in ep.groupby("run", sort=False):
        S = df_all[df_all.phase == "search"]; F = df_all[df_all.phase == "fresh"]
        model = df_all.model.iloc[0]; seed = int(df_all.seed.iloc[0]); ml = label(model)
        tids = sorted(S.loc[S.hid == D0, "task_id"]); ftids = sorted(F.loc[F.hid == D0, "task_id"])
        x0 = vec(S, D0, tids); fx0 = vec(F, D0, ftids) if len(ftids) else None
        split = dict(zip(S.task_id, S.split)); A_idx = np.array([split[t] == "A" for t in tids])
        sel = sels[run]
        fh = sorted(S.loc[S.arm == "freetext", "hid"].unique())
        price = {h: BITS7[f"{run}|{h}"] for h in fh}
        price3 = {h: BITS3.get(f"{run}|{h}", np.nan) for h in fh}
        sprice = {c: BITS7[f"struct|{c}"] for c in CIDS}
        # ---------------- per hypothesis (exploratory table; arm-2/3 selection uses these numbers)
        for h in CIDS + fh:
            xh = vec(S, h, tids); n10, n01 = nn(xh, x0)
            b = B if h in CIDS else price[h]
            perh.append(dict(run=run, model=ml, seed=seed, hid=h, kind="structured" if h in CIDS else "freetext", N=len(tids),
                             success=xh.mean(), gain=xh.mean() - x0.mean(), n10=n10, n01=n01, bits=b,
                             lm_bits_7b=sprice.get(h, price.get(h)), lm_bits_3b=BITS3.get(f"struct|{h}", price3.get(h)),
                             L_mcnemar=mcn(xh, x0, b), L_discpair=dpl(xh, x0, b), L_splitkl=skl(xh, x0, b),
                             L_mcnemar_lmprice=mcn(xh, x0, sprice[h]) if h in CIDS else np.nan,
                             success_lcb=cpl(xh, b)))
        # ---------------- arms
        def arm_row(arm, h, b, tidx=None, base_tids=tids, note=""):
            xh = vec(S, h, tids); xx0 = x0
            if tidx is not None: xh, xx0 = xh[tidx], x0[tidx]
            n10, n01 = nn(xh, xx0)
            return dict(run=run, model=ml, seed=seed, arm=arm, hid=h, bits=b, N=len(xh), success=xh.mean(),
                        default_success=xx0.mean(), gain=xh.mean() - xx0.mean(), n10=n10, n01=n01,
                        L_mcnemar=mcn(xh, xx0, b), L_discpair=dpl(xh, xx0, b), L_splitkl=skl(xh, xx0, b),
                        success_lcb=cpl(xh, b), certified=bool(mcn(xh, xx0, b) > 0), note=note)
        a2, a3, a4, a5 = sel["arm2_struct_ca"], sel["arm3_struct_emp"], sel["arm4_free_emp"], sel["arm5_free_ca"]
        rows = [arm_row("1_default", D0, 0.0),
                arm_row("2_struct_certaware", a2, B, note="PRIMARY"),
                arm_row("3_struct_empbest", a3, B),
                arm_row("4_free_empbest", a4, price[a4]),
                arm_row("5_free_certaware", a5, price[a5]),
                arm_row("6_holdout_struct_B", sel["arm6_holdout_struct"], 0.0, ~A_idx, note="selected on A"),
                arm_row("6_holdout_free_B", sel["arm6_holdout_free"], 0.0, ~A_idx, note="selected on A"),
                arm_row("7_arm2_config_LMprice", a2, sprice[a2], note="7B LM prior"),
                arm_row("7b_arm2_config_LMprice3B", a2, BITS3[f"struct|{a2}"], note="3B LM prior (robustness)")]
        # mixture prior (secondary): structured 5 bits, free text b+1; certification-aware over the union
        mix = [(h, B + 1) for h in CIDS] + [(h, price[h] + 1) for h in fh]
        hm, bm = max(mix, key=lambda p: (mcn(vec(S, p[0], tids), x0, p[1]), -[q[0] for q in mix].index(p[0])))
        rows.append(arm_row("8_mixture_certaware", hm, bm, note="secondary"))
        cert += rows
        # ---------------- environment level (arm-2 and arm-3 configurations), SEARCH tasks
        for arm, h in (("2_struct_certaware", a2), ("3_struct_empbest", a3)):
            for fam_col, nm in (("family_topic", "topic13"), ("family_fine", "fine48")):
                Dj = fam_diffs(S, h, tids, fam_col)
                a = DELTA * 2.0 ** (-B)
                envr.append(dict(run=run, model=ml, seed=seed, arm=arm, hid=h, families=nm, n=len(Dj), mean_D=Dj.mean(),
                                 L_kl=C.klpaired_lower(Dj, a), L_betting=C.betting_paired_lower(Dj, a, R=200),
                                 L_kl_b0=C.klpaired_lower(Dj, DELTA)))
        # ---------------- fresh validation (S3)
        if fx0 is not None:
            for r in rows:
                if r["arm"].startswith("6_") or r["arm"].startswith("8_") or r["arm"].startswith("7b"): continue
                h = r["hid"]
                if h not in set(F.hid): continue
                fxh = vec(F, h, ftids)
                fs = fxh.mean(); fg = fs - fx0.mean()
                s_ub = C.cp_upper(int(fxh.sum()), len(fxh), DELTA)
                g_ub = -C.mcnemar_gain_lower(fx0, fxh, DELTA)
                fresh.append(dict(run=run, model=ml, seed=seed, arm=r["arm"], hid=h, quantity="success", bits=r["bits"],
                                  certified_LB=r["success_lcb"], search_estimate=r["success"], fresh_estimate=fs,
                                  fresh_upper95=s_ub, N_fresh=len(fxh), covered=bool(r["success_lcb"] <= fs),
                                  strict_violation=bool(s_ub < r["success_lcb"]), prereg=r["arm"][0] in "123"))
                if r["arm"][0] != "1":
                    fresh.append(dict(run=run, model=ml, seed=seed, arm=r["arm"], hid=h, quantity="gain", bits=r["bits"],
                                      certified_LB=r["L_mcnemar"], search_estimate=r["gain"], fresh_estimate=fg,
                                      fresh_upper95=g_ub, N_fresh=len(fxh), covered=bool(r["L_mcnemar"] <= fg),
                                      strict_violation=bool(g_ub < r["L_mcnemar"]), prereg=r["arm"][0] in "23"))
    cert, perh, fresh, envr = map(pd.DataFrame, (cert, perh, fresh, envr))
    # clean wins (exploratory): minimum n10 needed at the observed n01 for the arm-2 selection
    c2 = cert[cert.arm == "2_struct_certaware"]
    cert["min_n10_needed_at_b"] = [min_clean_wins(int(r.N), int(r.n01), float(r.bits)) if r.arm.startswith(("2_", "3_", "7_")) and r.bits < 600 else np.nan
                                   for r in cert.itertuples()]
    cert.to_csv("results/certification_results_v3.csv", index=False)
    perh.to_csv("results/per_hypothesis_v3.csv", index=False)
    fresh.to_csv("results/fresh_validation_v3.csv", index=False)
    envr.to_csv("results/env_level_v3.csv", index=False)
    # ---------------- pooled seeds (secondary): per model, mean outcome over the 3 seeds per task
    pooled = []
    for ml, g in ep[ep.phase == "search"].groupby("model_label"):
        runs = sorted(g.run.unique())
        if len(runs) < 2: continue
        tids = sorted(set.intersection(*[set(g[(g.run == r) & (g.hid == D0)].task_id) for r in runs]))
        M = {h: np.mean([vec(g[g.run == r], h, tids) for r in runs], axis=0) for h in CIDS}
        lbs = {h: skl(M[h], M[D0], B) for h in CIDS}
        best = max(CIDS, key=lambda h: (lbs[h], -CIDS.index(h)))
        pooled.append(dict(model=ml, n_seeds=len(runs), N=len(tids), selected=best, gain=float(M[best].mean() - M[D0].mean()),
                           L_splitkl_b4=lbs[best], L_mcnemar_majority=np.nan))
    pd.DataFrame(pooled).to_csv("results/pooled_seed_v3.csv", index=False)
    # ---------------- endpoints
    a2 = cert[cert.arm == "2_struct_certaware"]
    n_runs_planned = 6
    ep_out = {
        "runs_completed": int(len(a2)),
        "PRIMARY_arm2_certified_runs": int(a2.certified.sum()),
        "PRIMARY_threshold": "5 of 6",
        "PRIMARY_met": bool(int(a2.certified.sum()) >= 5),
        "S1_median_arm2_L_pp": float(np.median(list(a2.L_mcnemar) + [np.nan] * 0) * 100) if len(a2) else None,
        "S1_median_counting_missing_as_fail": None,
        "S1_met": bool(len(a2) == n_runs_planned and np.median(a2.L_mcnemar) * 100 >= 2.0),
        "S2_arm7_certified_runs": int(cert[cert.arm == "7_arm2_config_LMprice"].certified.sum()),
        "S2_arm5_certified_runs": int(cert[cert.arm == "5_free_certaware"].certified.sum()),
        "S2_met": bool(cert[cert.arm == "7_arm2_config_LMprice"].certified.sum() == 0 and
                       cert[cert.arm == "5_free_certaware"].certified.sum() < a2.certified.sum()),
        "S3_prereg_comparisons": int(fresh.prereg.sum()) if len(fresh) else 0,
        "S3_coverage": float(fresh[fresh.prereg].covered.mean()) if len(fresh) else None,
        "S3_strict_violations": int(fresh[fresh.prereg].strict_violation.sum()) if len(fresh) else None,
        "S4_arm6_struct_certified_runs": int(cert[cert.arm == "6_holdout_struct_B"].certified.sum()),
        "S4_met": bool(a2.certified.sum() >= cert[cert.arm == "6_holdout_struct_B"].certified.sum()),
        "S5_env_topic13_certified_runs_arm2": int((envr[(envr.arm == "2_struct_certaware") & (envr.families == "topic13")].L_kl > 0).sum()),
    }
    if len(a2) < n_runs_planned:
        vals = list(a2.L_mcnemar * 100) + [-np.inf] * (n_runs_planned - len(a2))
        ep_out["S1_median_counting_missing_as_fail"] = float(np.median(vals))
    json.dump(ep_out, open("results/endpoints_v3.json", "w"), indent=1)
    print(json.dumps(ep_out, indent=1))

if __name__ == "__main__":
    main()
