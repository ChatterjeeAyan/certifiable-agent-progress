"""v4 analysis (pre-registered quantities first; exploratory ones flagged). Run from coding_v4_fresh/:
    python harness/run_analysis4.py
Inputs : data/episodes_v4_<run>.jsonl, data/freetext_scaffolds_v4_<run>.jsonl, results/selections_v4.jsonl,
         data/lm_bits_v4.jsonl
Outputs: results/certification_results_v4.csv, per_hypothesis_v4.csv, fresh_validation_v4.csv, pooled_seed_v4.csv,
         env_level_v4.csv, compute_matched_v4.csv, endpoints_v4.json, results/episodes_v4.parquet
Same certificates and arms as v3 (run_analysis3.py), plus arm 9: the arm-2 configuration against the compute-matched
default cm_k* (k* = the configuration's maximum number of calls per task, capped at 5), certified at b = 4.
"""
import glob, json, math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import certs as C, agent4 as G

DELTA = 0.05
B = G.B_STRUCT
CIDS = [c["cid"] for c in G.configs()]
CFG = {c["cid"]: c for c in G.configs()}
D0 = G.DEFAULT_CID
N_CM = 5
PLANNED_RUNS = 9
PRIMARY_THRESHOLD = 7


def bits_map(p="data/lm_bits_v4.jsonl"):
    d = {}
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l); d[(r["model"], r["condition"], r["id"])] = r["bits"]
    return d
BITS = bits_map()
def price(model, cond, i): return BITS.get((model, cond, i), np.nan)
P7, P32 = "Qwen2.5-7B-Instruct", "Qwen2.5-32B-Instruct"


def label(model):
    for s in ("32B", "14B", "7B"):
        if s in model: return f"Coder-{s}"
    return model


def load():
    rows = []
    for p in sorted(glob.glob("data/episodes_v4_*.jsonl")):
        rows += [json.loads(l) for l in open(p)]
    ep = pd.DataFrame(rows)
    ep["run"] = "coder-" + ep["model"].map(label).str.split("-").str[1].str.lower() + "_s" + ep["seed"].astype(str)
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


def break_even(xh, x0):
    if mcn(xh, x0, 0.0) <= 0: return 0.0
    lo, hi = 0.0, 4000.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if mcn(xh, x0, mid) > 0: lo = mid
        else: hi = mid
    return lo


def fam_diffs(df, hid, tids, fam_col, base=D0):
    T = df[df.hid == D0].set_index("task_id")[fam_col]
    xh, x0 = vec(df, hid, tids), vec(df, base, tids)
    s = pd.DataFrame({"f": [T[t] for t in tids], "d": xh - x0})
    return s.groupby("f")["d"].mean().values


def kstar(cid):
    return min(G.max_calls(CFG[cid]), N_CM)


def main():
    ep = load(); os.makedirs("results", exist_ok=True)
    ep.drop(columns=["program"]).to_parquet("results/episodes_v4.parquet", index=False)
    sels = {}
    for l in open("results/selections_v4.jsonl"):
        r = json.loads(l); sels[r["run"]] = r
    cert, perh, fresh, envr, cmt = [], [], [], [], []
    for run, df_all in ep.groupby("run", sort=False):
        S = df_all[df_all.phase == "search"]; F = df_all[df_all.phase == "fresh"]
        model = df_all.model.iloc[0]; seed = int(df_all.seed.iloc[0]); ml = label(model)
        tids = sorted(S.loc[S.hid == D0, "task_id"]); ftids = sorted(F.loc[F.hid == D0, "task_id"])
        x0 = vec(S, D0, tids); fx0 = vec(F, D0, ftids) if len(ftids) else None
        split = dict(zip(S.task_id, S.split)); A_idx = np.array([split[t] == "A" for t in tids])
        sel = sels[run]
        fh = sorted(S.loc[S.arm == "freetext", "hid"].unique())
        fprice = {h: price(P7, "meta", f"{run}|{h}") for h in fh}
        sprice = {c: price(P7, "meta", f"struct|{c}") for c in CIDS}
        # ---------------- per hypothesis (structured, free text, compute-matched)
        for h in CIDS + fh + [f"cm_k{k}" for k in range(1, N_CM + 1)]:
            xh = vec(S, h, tids); n10, n01 = nn(xh, x0)
            kind = "structured" if h in CIDS else ("cm" if h.startswith("cm_") else "freetext")
            b = B if kind == "structured" else (fprice[h] if kind == "freetext" else 0.0)
            calls = S.loc[S.hid == h, "n_calls"].mean()
            perh.append(dict(run=run, model=ml, seed=seed, hid=h, kind=kind, N=len(tids), success=xh.mean(),
                             gain=xh.mean() - x0.mean(), n10=n10, n01=n01, bits=b, mean_calls=calls,
                             lm_bits_7b=sprice.get(h, fprice.get(h, np.nan)),
                             lm_bits_32b=price(P32, "meta", f"struct|{h}") if kind == "structured" else price(P32, "meta", f"{run}|{h}"),
                             lm_bits_7b_menu=price(P7, "menu", f"struct|{h}") if kind == "structured" else price(P7, "menu", f"{run}|{h}"),
                             L_mcnemar=mcn(xh, x0, b), L_discpair=dpl(xh, x0, b), L_splitkl=skl(xh, x0, b),
                             success_lcb=cpl(xh, b)))
        # ---------------- arms
        def arm_row(arm, h, b, tidx=None, base=D0, note=""):
            xh = vec(S, h, tids); xb = vec(S, base, tids)
            if tidx is not None: xh, xb = xh[tidx], xb[tidx]
            n10, n01 = nn(xh, xb)
            return dict(run=run, model=ml, seed=seed, arm=arm, hid=h, baseline=base, bits=b, N=len(xh), success=xh.mean(),
                        default_success=xb.mean(), gain=xh.mean() - xb.mean(), n10=n10, n01=n01,
                        L_mcnemar=mcn(xh, xb, b), L_discpair=dpl(xh, xb, b), L_splitkl=skl(xh, xb, b),
                        success_lcb=cpl(xh, b), certified=bool(mcn(xh, xb, b) > 0),
                        mean_calls=S.loc[S.hid == h, "n_calls"].mean(), break_even_bits=break_even(xh, xb), note=note)
        a2, a3, a4, a5 = sel["arm2_struct_ca"], sel["arm3_struct_emp"], sel["arm4_free_emp"], sel["arm5_free_ca"]
        ks = kstar(a2); kbar = int(min(max(round(S.loc[S.hid == a2, "n_calls"].mean()), 1), N_CM))
        rows = [arm_row("1_default", D0, 0.0),
                arm_row("2_struct_certaware", a2, B, note="PRIMARY"),
                arm_row("3_struct_empbest", a3, B),
                arm_row("4_free_empbest", a4, fprice[a4]),
                arm_row("5_free_certaware", a5, fprice[a5]),
                arm_row("6_holdout_struct_B", sel["arm6_holdout_struct"], 0.0, ~A_idx, note="selected on A"),
                arm_row("6_holdout_free_B", sel["arm6_holdout_free"], 0.0, ~A_idx, note="selected on A"),
                arm_row("7_arm2_config_LMprice", a2, sprice[a2], note="7B LM prior"),
                arm_row("7b_arm2_config_LMprice32B", a2, price(P32, "meta", f"struct|{a2}"), note="32B LM prior (robustness)"),
                arm_row("7c_arm2_config_LMprice_menu", a2, price(P7, "menu", f"struct|{a2}"), note="7B menu-conditioned (exploratory)"),
                arm_row("9_arm2_vs_computematched", a2, B, base=f"cm_k{ks}", note=f"S6: vs cm_k{ks} (max calls)"),
                arm_row("9b_arm2_vs_cm_meancalls", a2, B, base=f"cm_k{kbar}", note=f"exploratory: vs cm_k{kbar} (mean calls)"),
                arm_row("9c_cm_kstar_vs_default", f"cm_k{ks}", 0.0, note="exploratory: compute-matched default vs default")]
        mix = [(h, B + 1) for h in CIDS] + [(h, fprice[h] + 1) for h in fh]
        hm, bm = max(mix, key=lambda p: (mcn(vec(S, p[0], tids), x0, p[1]), -[q[0] for q in mix].index(p[0])))
        rows.append(arm_row("8_mixture_certaware", hm, bm, note="secondary"))
        cert += rows
        # ---------------- compute-matched detail (exploratory): pass@k oracle and MBR choice per k
        sp = S[S.arm == "cm"]
        for k in range(1, N_CM + 1):
            g = sp[sp.hid == f"cm_k{k}"].set_index("task_id").loc[tids]
            cmt.append(dict(run=run, model=ml, seed=seed, k=k, mbr_success=g.passed.mean(),
                            pass_at_k_oracle=np.mean([max(v) for v in g.sample_passed]), mean_calls=k))
        # ---------------- environment level: arm-2 configuration, contests (primary env unit) and 6 topic families
        for arm, h, base in (("2_struct_certaware", a2, D0), ("3_struct_empbest", a3, D0), ("9_arm2_vs_computematched", a2, f"cm_k{ks}")):
            for fam_col, nm in (("family_fine", "contests"), ("family_topic", "topic6")):
                Dj = fam_diffs(S, h, tids, fam_col, base)
                a = DELTA * 2.0 ** (-B)
                envr.append(dict(run=run, model=ml, seed=seed, arm=arm, hid=h, families=nm, n=len(Dj), mean_D=Dj.mean(),
                                 L_kl=C.klpaired_lower(Dj, a), L_betting=C.betting_paired_lower(Dj, a, R=200),
                                 L_kl_b0=C.klpaired_lower(Dj, DELTA)))
        # ---------------- fresh validation (S3 as in v3: success of arms 1-3, gain of arms 2-3; arm 9 secondary)
        if fx0 is not None:
            for r in rows:
                if r["arm"].startswith(("6_", "8_", "7b", "7c", "9b", "9c")): continue
                h = r["hid"]
                if h not in set(F.hid): continue
                base = r["baseline"]
                fxh = vec(F, h, ftids); fxb = vec(F, base, ftids)
                fs = fxh.mean(); fg = fs - fxb.mean()
                s_ub = C.cp_upper(int(fxh.sum()), len(fxh), DELTA)
                g_ub = -C.mcnemar_gain_lower(fxb, fxh, DELTA)
                if not r["arm"].startswith("9_"):
                    fresh.append(dict(run=run, model=ml, seed=seed, arm=r["arm"], hid=h, quantity="success", bits=r["bits"],
                                      certified_LB=r["success_lcb"], search_estimate=r["success"], fresh_estimate=fs,
                                      fresh_upper95=s_ub, N_fresh=len(fxh), covered=bool(r["success_lcb"] <= fs),
                                      strict_violation=bool(s_ub < r["success_lcb"]), prereg=r["arm"][0] in "123"))
                if r["arm"][0] != "1":
                    fresh.append(dict(run=run, model=ml, seed=seed, arm=r["arm"], hid=h, quantity="gain", bits=r["bits"],
                                      baseline=base, certified_LB=r["L_mcnemar"], search_estimate=r["gain"], fresh_estimate=fg,
                                      fresh_upper95=g_ub, N_fresh=len(fxh), covered=bool(r["L_mcnemar"] <= fg),
                                      strict_violation=bool(g_ub < r["L_mcnemar"]), prereg=r["arm"][0] in "23"))
    cert, perh, fresh, envr, cmt = map(pd.DataFrame, (cert, perh, fresh, envr, cmt))
    cert.to_csv("results/certification_results_v4.csv", index=False)
    perh.to_csv("results/per_hypothesis_v4.csv", index=False)
    fresh.to_csv("results/fresh_validation_v4.csv", index=False)
    envr.to_csv("results/env_level_v4.csv", index=False)
    cmt.to_csv("results/compute_matched_v4.csv", index=False)
    pooled = []
    for ml, g in ep[ep.phase == "search"].groupby("model_label"):
        runs = sorted(g.run.unique())
        if len(runs) < 2: continue
        tids = sorted(set.intersection(*[set(g[(g.run == r) & (g.hid == D0)].task_id) for r in runs]))
        M = {h: np.mean([vec(g[g.run == r], h, tids) for r in runs], axis=0) for h in CIDS}
        lbs = {h: skl(M[h], M[D0], B) for h in CIDS}
        best = max(CIDS, key=lambda h: (lbs[h], -CIDS.index(h)))
        pooled.append(dict(model=ml, n_seeds=len(runs), N=len(tids), selected=best, gain=float(M[best].mean() - M[D0].mean()),
                           L_splitkl_b4=lbs[best]))
    pd.DataFrame(pooled).to_csv("results/pooled_seed_v4.csv", index=False)
    a2 = cert[cert.arm == "2_struct_certaware"]; a9 = cert[cert.arm == "9_arm2_vs_computematched"]
    n_cert = int(a2.certified.sum())
    vals = list(a2.L_mcnemar * 100) + [-np.inf] * (PLANNED_RUNS - len(a2))
    pr = fresh[fresh.prereg] if len(fresh) else fresh
    out = {
        "runs_completed": int(len(a2)), "runs_planned": PLANNED_RUNS,
        "PRIMARY_arm2_certified_runs": n_cert, "PRIMARY_threshold": f"{PRIMARY_THRESHOLD} of {PLANNED_RUNS}",
        "PRIMARY_met": bool(n_cert >= PRIMARY_THRESHOLD),
        "S1_median_arm2_L_pp_counting_missing_as_fail": float(np.median(vals)),
        "S1_met": bool(np.median(vals) >= 2.0),
        "S2_arm7_certified_runs": int(cert[cert.arm == "7_arm2_config_LMprice"].certified.sum()),
        "S2_arm5_certified_runs": int(cert[cert.arm == "5_free_certaware"].certified.sum()),
        "S2_met": bool(cert[cert.arm == "7_arm2_config_LMprice"].certified.sum() == 0 and
                       cert[cert.arm == "5_free_certaware"].certified.sum() < n_cert),
        "S3_prereg_comparisons": int(len(pr)), "S3_coverage": float(pr.covered.mean()) if len(pr) else None,
        "S3_strict_violations": int(pr.strict_violation.sum()) if len(pr) else None,
        "S3_met": bool(len(pr) and pr.covered.mean() >= 0.95 and pr.strict_violation.sum() == 0),
        "S4_arm6_struct_certified_runs": int(cert[cert.arm == "6_holdout_struct_B"].certified.sum()),
        "S4_met": bool(n_cert >= cert[cert.arm == "6_holdout_struct_B"].certified.sum()),
        "S5_env_contests_certified_runs_arm2_kl": int((envr[(envr.arm == "2_struct_certaware") & (envr.families == "contests")].L_kl > 0).sum()),
        "S5_env_contests_certified_runs_arm2_betting": int((envr[(envr.arm == "2_struct_certaware") & (envr.families == "contests")].L_betting > 0).sum()),
        "S6_arm2_vs_computematched_certified_runs": int(a9.certified.sum()),
        "S6_by_model": {m: int(g.certified.sum()) for m, g in a9.groupby("model")},
        "S6_kstar_by_run": dict(zip(a9.run, a9.baseline)),
    }
    json.dump(out, open("results/endpoints_v4.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
