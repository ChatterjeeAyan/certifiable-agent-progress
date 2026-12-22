"""G1 analysis: re-certify the v3 outcomes at the new LM prices (no new agent outcomes are used).
    python harness/analyze_g1.py
Inputs : results/lm_bits_g1_raw.jsonl (lm_score.py output, all models x conditions),
         ../coding_v3_replication/results/per_hypothesis_v3.csv and certification_results_v3.csv (saved v3 counts),
         ../coding_v3_replication/data/lm_bits_7b.jsonl (paper's Q4_0 prices, for the reproduction check)
Outputs: results/lm_bits_menu_conditioned.csv  (configuration, model, condition, bits)
         results/g1_verdicts.csv                (per v3 run x pricing model x condition)
         results/g1_summary.json
Certificate: exact conditional McNemar (coding_v3_replication/harness/certs.py), delta = 0.05, level delta 2^-b.
"""
import json, os, sys, math
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
V3 = os.path.join(os.path.dirname(ROOT), "coding_v3_replication")
sys.path.insert(0, os.path.join(V3, "harness"))
import certs as C, agent3 as G

DELTA = 0.05
ARM2 = None  # read from the v3 certification table (resample_self_r3 in all six runs)


def mcn_counts(n10, n01, N, b):
    xh = np.r_[np.ones(n10), np.zeros(n01), np.zeros(N - n10 - n01)].astype(int)
    x0 = np.r_[np.zeros(n10), np.ones(n01), np.zeros(N - n10 - n01)].astype(int)
    return C.mcnemar_gain_lower(xh, x0, DELTA * 2.0 ** (-b))


def break_even(n10, n01, N):
    """largest b (bits, 0.01 resolution) with L > 0, or 0 if none."""
    if mcn_counts(n10, n01, N, 0.0) <= 0: return 0.0
    lo, hi = 0.0, 2000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if mcn_counts(n10, n01, N, mid) > 0: lo = mid
        else: hi = mid
    return lo


def main():
    raw = pd.DataFrame([json.loads(l) for l in open(os.path.join(ROOT, "results", "lm_bits_g1_raw.jsonl"))])
    items = pd.DataFrame([json.loads(l) for l in open(os.path.join(ROOT, "data", "items_g1.jsonl"))])
    meta = items.drop_duplicates("id").set_index("id")[["kind", "cid"]]
    raw = raw.join(meta, on="id")
    out = raw.rename(columns={"id": "configuration"})[["configuration", "kind", "model", "condition", "bits", "n_tokens"]]
    out.sort_values(["model", "condition", "kind", "configuration"]).to_csv(
        os.path.join(ROOT, "results", "lm_bits_menu_conditioned.csv"), index=False)

    # reproduction check: bf16 7B-Instruct, uncond, vs the paper's Q4_0 GGUF prices
    q4 = {json.loads(l)["id"]: json.loads(l)["bits"] for l in open(os.path.join(V3, "data", "lm_bits_7b.jsonl"))}
    chk = raw[(raw.condition == "uncond") & (raw.model == "Qwen2.5-7B-Instruct")].copy()
    chk["bits_q4_paper"] = chk.id.map(q4)
    repro = dict(n=int(len(chk)), max_abs_diff=float((chk.bits - chk.bits_q4_paper).abs().max()) if len(chk) else None,
                 median_rel_diff=float(((chk.bits - chk.bits_q4_paper) / chk.bits_q4_paper).median()) if len(chk) else None)

    perh = pd.read_csv(os.path.join(V3, "results", "per_hypothesis_v3.csv"))
    cert = pd.read_csv(os.path.join(V3, "results", "certification_results_v3.csv"))
    a2 = cert[cert.arm == "2_struct_certaware"].set_index("run")
    rows = []
    for (model, cond), g in raw.groupby(["model", "condition"]):
        price = dict(zip(g.id, g.bits))
        for run, r2 in a2.iterrows():
            cid = r2.hid
            b2 = price[f"struct|{cid}"]
            L2 = mcn_counts(int(r2.n10), int(r2.n01), int(r2.N), b2)
            # arm 5 re-run at the new prices: certification-aware choice among the run's 4 free-text proposals
            ft = perh[(perh.run == run) & (perh.kind == "freetext")]
            best = None
            for f in ft.itertuples():
                b = price[f"{run}|{f.hid}"]
                L = mcn_counts(int(f.n10), int(f.n01), int(f.N), b)
                if best is None or L > best[2]: best = (f.hid, b, L)
            # arm 7 analogue at the new prices, and the certification-aware structured choice when every one of the
            # 16 configurations is charged its own LM price (exploratory: the prior is then not uniform)
            st = perh[(perh.run == run) & (perh.kind == "structured")]
            bestS = max(((s.hid, price[f"struct|{s.hid}"], mcn_counts(int(s.n10), int(s.n01), int(s.N), price[f"struct|{s.hid}"]))
                         for s in st.itertuples()), key=lambda t: t[2])
            rows.append(dict(run=run, model_v3=r2.model, seed=int(r2.seed), pricing_model=model, condition=cond,
                             arm2_config=cid, arm2_bits=b2, arm2_L=L2, arm2_certified=bool(L2 > 0),
                             arm2_break_even_bits=break_even(int(r2.n10), int(r2.n01), int(r2.N)),
                             default_bits=price["struct|repair_vis_r0"],
                             arm2_bits_minus_default=b2 - price["struct|repair_vis_r0"],
                             free_best_hid=best[0], free_best_bits=best[1], free_best_L=best[2],
                             free_certified=bool(best[2] > 0),
                             lmprior_struct_best=bestS[0], lmprior_struct_bits=bestS[1], lmprior_struct_L=bestS[2],
                             lmprior_struct_certified=bool(bestS[2] > 0)))
    V = pd.DataFrame(rows)
    V.to_csv(os.path.join(ROOT, "results", "g1_verdicts.csv"), index=False)
    summ = {"reproduction_7B_uncond_vs_paper_Q4_0": repro, "by_model_condition": []}
    for (m, c), g in V.groupby(["pricing_model", "condition"]):
        summ["by_model_condition"].append(dict(
            pricing_model=m, condition=c, arm2_bits=round(float(g.arm2_bits.iloc[0]), 1),
            default_bits=round(float(g.default_bits.iloc[0]), 1),
            arm2_certified_runs=int(g.arm2_certified.sum()), free_certified_runs=int(g.free_certified.sum()),
            lmprior_struct_certified_runs=int(g.lmprior_struct_certified.sum()),
            free_bits_range=[round(float(raw[(raw.model == m) & (raw.condition == c) & (raw.kind == "freetext")].bits.min()), 0),
                             round(float(raw[(raw.model == m) & (raw.condition == c) & (raw.kind == "freetext")].bits.max()), 0)]))
    json.dump(summ, open(os.path.join(ROOT, "results", "g1_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
