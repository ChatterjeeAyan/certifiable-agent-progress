"""Study A5 analysis (prereg Sec. 6). Reads results/episodes/*.jsonl, results/selections_a5.jsonl, data/lm_bits_a5.jsonl.
Writes results/a5_runs.csv, results/a5_configs.csv, results/a5_subsample.csv, results/a5_endpoints.json, results/results_summary_a5.md and
results/table_a5_main.tex.
Usage: python harness/analysis5.py
"""
import glob, json, math, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certs5 as C
import menu5 as M

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
DELTA = 0.05
AGENTS = {"qwen7b": "7B", "qwen14b": "14B", "qwen32b": "32B"}


def load(p):
    out = []
    for line in open(p):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


SUB_NS = (12, 24, 36, 48, 72)   # prereg S6
SUB_DRAWS = 50


def restrict(S, scene, keep):
    keep = set(keep)
    S2 = {c: {t: v for t, v in d.items() if scene[t] in keep} for c, d in S.items()}
    return S2, {t: s for t, s in scene.items() if s in keep}


def subsample_curve(S, scene, agent, seed):
    """S6: re-apply the selection rule on random subsets of n search scenes and certify at 4 bits."""
    import hashlib
    scenes = sorted(set(scene.values()))
    out = []
    for n in SUB_NS:
        if n > len(scenes):
            continue
        draws = 1 if n == len(scenes) else SUB_DRAWS
        for d in range(draws):
            rs = np.random.default_rng(int(hashlib.sha256(f"a5sub|{agent}|{seed}|{n}|{d}".encode()).hexdigest()[:8], 16))
            keep = scenes if draws == 1 else list(rs.choice(scenes, n, replace=False))
            S2, sc2 = restrict(S, scene, keep)
            tasks = sorted(S2["c00"])
            _, z0 = C.scene_means(S2["c00"], sc2, tasks)
            rows = []
            for c in C.CIDS[1:]:
                _, zc = C.scene_means(S2[c], sc2, tasks)
                e = C.cb.paired_env_bounds(zc, z0, DELTA, C.MENU_BITS, n_perm=50)
                rows.append(dict(config=c, L_env_bet=e["lb_bet"], L_env_kl=e["lb_kl"], gain_env=e["diff"]))
            best = max(rows, key=lambda r: (r["L_env_bet"], -C.CIDS.index(r["config"])))
            out.append(dict(agent=agent, seed=seed, n=n, draw=d, selected=best["config"], L_env_bet=best["L_env_bet"],
                            L_env_kl=best["L_env_kl"], gain_env=best["gain_env"]))
    return out


def main():
    prices = {r["config"]: r["bits"] for r in load(os.path.join(HERE, "data", "lm_bits_a5.jsonl"))}
    sels = {(s["agent"], s["seed"]): s for s in load(os.path.join(R, "selections_a5.jsonl"))}
    runs, cfg_rows, sub_rows = [], [], []
    for f in sorted(glob.glob(os.path.join(R, "episodes", "*_s*.jsonl"))):
        eps = load(f)
        agent, seed = eps[0]["agent"], eps[0]["seed"]
        S, scene = C.matrices(eps, "search")
        if len(S) < 16:
            continue
        n_env = len(set(scene.values()))
        limit = n_env - math.log2(1 / DELTA)
        for c in C.CIDS[1:]:
            r = C.compare(S, scene, c)
            r.update(agent=agent, seed=seed, text_bits=prices.get(c, float("nan")))
            cfg_rows.append(r)
        sel = sels.get((agent, seed))
        if sel is None:
            continue
        h = sel["selected"]
        r4 = C.compare(S, scene, h)
        # S7: selected vs runner-up under the same rule, both chosen: 8 bits
        ranked = sorted([r for r in cfg_rows if r["agent"] == agent and r["seed"] == seed],
                        key=lambda r: (r["L_env_bet"], -C.CIDS.index(r["config"])), reverse=True)
        ru = ranked[1]["config"] if ranked[0]["config"] == h else ranked[0]["config"]
        r7 = C.compare(S, scene, h, b=ru, bits=2 * C.MENU_BITS)
        sub_rows += subsample_curve(S, scene, agent, seed)
        tb = prices[h]
        rt = C.compare(S, scene, h, bits=tb)
        emp = max(C.CIDS[1:], key=lambda c: (np.mean(list(S[c].values())), -C.CIDS.index(c)))
        Ss, scs = C.matrices(eps, "sealed")
        sealed = C.compare(Ss, scs, h, bits=0.0) if h in Ss and "c00" in Ss else None
        tok = {c: np.mean([e["prompt_tokens"] + e["completion_tokens"] for e in eps if e["config"] == c and e["split"] == "search"])
               for c in (h, "c00")}
        over = np.mean([e["overflow"] for e in eps])
        runs.append(dict(agent=AGENTS.get(agent, agent), seed=seed, n_env=n_env, N=r4["N"], selected=h,
                         knobs=M.serialize(M.CONFIGS[C.CIDS.index(h)]).split("\nSTRATEGY")[0].replace("\n", "; ") +
                         ("; expert" if M.CONFIGS[C.CIDS.index(h)]["strategy"] == M.EXPERT else "; generic"),
                         default_succ=r4["succ_base"], sel_succ=r4["succ"], gain_env=r4["gain_env"], gain_task=r4["gain_task"],
                         L_env_bet_4=r4["L_env_bet"], L_env_kl_4=r4["L_env_kl"], L_env_eb_4=r4["L_env_eb"],
                         ev_env_product=r4["ev_env_product_bits"], env_better=r4["env_better"], env_worse=r4["env_worse"],
                         n10=r4["n10"], n01=r4["n01"], ev_task=r4["ev_task_bits"], L_task_4=r4["L_task_mcnemar"],
                         text_bits=tb, text_above_limit=tb > limit, L_env_bet_text=rt["L_env_bet"], L_env_kl_text=rt["L_env_kl"],
                         L_env_eb_text=rt["L_env_eb"], L_task_text=rt["L_task_mcnemar"], empirical_best=emp,
                         sealed_gain_env=sealed["gain_env"] if sealed else np.nan,
                         sealed_gain_task=sealed["gain_task"] if sealed else np.nan,
                         sealed_L_env_0=sealed["L_env_bet"] if sealed else np.nan,
                         sealed_L_task_0=sealed["L_task_mcnemar"] if sealed else np.nan,
                         sealed_n_env=sealed["n_env"] if sealed else 0,
                         tokens_sel=tok[h], tokens_default=tok["c00"], overflow_rate=over,
                         runner_up=ru, ru_gain_env=r7["gain_env"], ru_gain_task=r7["gain_task"],
                         ru_L_env_bet_8=r7["L_env_bet"], ru_L_task_8=r7["L_task_mcnemar"]))
    Rn = pd.DataFrame(runs).sort_values(["agent", "seed"], key=lambda s: s.map({"7B": 0, "14B": 1, "32B": 2}) if s.name == "agent" else s)
    Cf = pd.DataFrame(cfg_rows)
    Rn.to_csv(os.path.join(R, "a5_runs.csv"), index=False)
    Cf.to_csv(os.path.join(R, "a5_configs.csv"), index=False)
    Sb = pd.DataFrame(sub_rows)
    Sb.to_csv(os.path.join(R, "a5_subsample.csv"), index=False)
    sub_curve = (Sb.assign(cert=Sb.L_env_bet > 0).groupby(["agent", "n"]).cert.mean().unstack().round(3).to_dict("index")
                 if len(Sb) else {})
    ep = dict(P1_certified_runs=int((Rn.L_env_bet_4 > 0).sum()), P1_runs=len(Rn), P1_met=bool((Rn.L_env_bet_4 > 0).sum() >= 7),
              S1_task_certified=int((Rn.L_task_4 > 0).sum()),
              S2_text_kl_or_eb_certified=int(((Rn.L_env_kl_text > 0) | (Rn.L_env_eb_text > 0)).sum()),
              S2_text_bet_certified=int((Rn.L_env_bet_text > 0).sum()),
              S2_text_task_certified=int((Rn.L_task_text > 0).sum()),
              S3_sealed_cover=int((Rn.sealed_gain_env >= Rn.L_env_bet_4).sum()),
              S3_sealed_env_certified_0bits=int((Rn.sealed_L_env_0 > 0).sum()),
              S6_certified_fraction_by_n=sub_curve,
              S7_runner_up_env_certified_8bits=int((Rn.ru_L_env_bet_8 > 0).sum()),
              S7_runner_up_task_certified_8bits=int((Rn.ru_L_task_8 > 0).sum()),
              text_bits_range=[float(min(Cf.text_bits)), float(max(Cf.text_bits))] if len(Cf) else None)
    json.dump(ep, open(os.path.join(R, "a5_endpoints.json"), "w"), indent=1)
    def num(x, d):
        if not np.isfinite(x):
            return "---"
        t = f"{x:+.{d}f}"
        return t.replace("-", "$-$")

    def rng(s, k=100, d=1):
        s = s.dropna()
        if not len(s):
            return "---"
        return num(s.min() * k, d) + "--" + num(s.max() * k, d)
    lines = []
    for a, g in Rn.groupby("agent", sort=False):
        lines.append(f"{a} & {g.default_succ.min()*100:.0f}--{g.default_succ.max()*100:.0f} & {rng(g.gain_env)} & "
                     f"{rng(g.L_env_bet_4)} ({int((g.L_env_bet_4>0).sum())}) & {rng(g.L_task_4)} ({int((g.L_task_4>0).sum())}) & "
                     f"{g.text_bits.min():.0f}--{g.text_bits.max():.0f} & {rng(g.L_env_bet_text, d=0)} & {rng(g.sealed_gain_env)} \\\\")
    open(os.path.join(R, "table_a5_main.tex"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(R, "results_summary_a5.md"), "w") as f:
        f.write("# Study A5 results\n\n## Endpoints\n\n```\n" + json.dumps(ep, indent=1) + "\n```\n\n## Runs\n\n")
        f.write(Rn.to_string(index=False) + "\n")
    print(json.dumps(ep, indent=1)); print(Rn[["agent", "seed", "selected", "default_succ", "gain_env", "L_env_bet_4", "L_task_4",
                                               "text_bits", "L_env_bet_text", "sealed_gain_env", "sealed_L_env_0"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
