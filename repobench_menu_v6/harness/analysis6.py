"""Study R6: every registered endpoint from results/AGENT_b{0,1,2}.jsonl and results/selections_r6.jsonl (prereg Sec. 5).
python harness/analysis6.py [RESULTS_DIR]   -> r6_runs.csv, r6_subsets.csv, r6_summary.json, table_r6_*.tex in RESULTS_DIR"""
import hashlib, json, math, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import certs6 as C
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results")
AG = {"starcoder2-7b": "StarCoder2-7B", "deepseek-6.7b": "DeepSeek-Coder-6.7B", "qwen3coder-30b": "Qwen3-Coder-30B"}
NS, REPS, P1 = (12, 41, 72, 120, 240), 200, json.load(open(os.path.join(os.path.dirname(HERE), "prereg", "p1.json")))["threshold"]
NEED = C.MENU + math.log2(1 / C.DELTA)
def load(fn): return [json.loads(l) for l in open(fn)]
def bet_rejects_zero(D, b, n_perm, rng):
    """L_bet(D[k]) > 0 for each row k: averaged capital against m = 1/2 reaches 2^b/delta (the capital decreases in m,
    so this is equivalent to the bound of certbounds.betting_lower being above 1/2). Orderings: the given one and random ones."""
    X = (np.asarray(D) + 1) / 2; K, n = X.shape; L = math.log(2 ** b / C.DELTA); t = np.arange(1, n + 1)
    P = np.stack([np.arange(n)] + [rng.permutation(n) for _ in range(n_perm - 1)]); Z = X[:, P]                       # K x perm x n
    mu = (0.5 + np.cumsum(Z, -1)) / (t + 1); mup = np.concatenate([np.full((K, n_perm, 1), .5), mu[..., :-1]], -1)
    s2 = (0.25 + np.cumsum((Z - mup) ** 2, -1)) / (t + 1); s2p = np.concatenate([np.full((K, n_perm, 1), .25), s2[..., :-1]], -1)
    lam = np.minimum(np.sqrt(2 * L / (s2p * t * np.log1p(t))), .75 / .5); cap = np.log1p(lam * (Z - .5)).sum(-1)
    m = cap.max(-1, keepdims=True); return m[:, 0] + np.log(np.exp(cap - m).mean(-1)) >= L
def counts(S, T, h): a = np.array([S[h][t] for t in T]); b = np.array([S["c00"][t] for t in T]); return int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
def main():
    sel = {(s["agent"], s["block"]): s for s in load(os.path.join(R, "selections_r6.jsonl"))}; runs, subs = [], []
    for ag in AG:
        for b in (0, 1, 2):
            fn = os.path.join(R, f"{ag}_b{b}.jsonl")
            if (ag, b) not in sel or not os.path.exists(fn): print("MISSING", ag, b); continue
            rows = load(fn); s = sel[ag, b]; cids, envs, D, S, T = C.matrix([r for r in rows if r["split"] == "search"], "search")
            assert len(cids) == 15 and len(envs) == 240 and len(T) == 960 and all(len(S[c]) == 960 for c in S)
            raw = open(fn, "rb").read().split(b"\n"); n_s = sum(r["split"] == "search" for r in rows)                  # search rows come first
            assert hashlib.sha256(b"\n".join(raw[:n_s]) + b"\n").hexdigest() == s["sha256"], "search rows changed after selection"
            k, L = C.select(cids, D); h = cids[k]; assert h == s["selected"]
            d = D[k]; n10, n01 = counts(S, T, h); o = [i for i in range(15) if i != k]; ru = o[int(np.argmax([L[i] for i in o]))]
            Lr = C.L_bet(D[k] - D[ru], 8) if np.abs(D[k] - D[ru]).max() <= 1 else 2 * C.L_bet((D[k] - D[ru]) / 2, 8)
            _, es, DS, SS, TS = C.matrix([r for r in rows if r["split"] == "sealed" and r["config"] in ("c00", h)], "sealed"); z = DS[0]; assert len(es) == 70
            pt = {c: np.mean([r["prompt_tokens"] for r in rows if r["split"] == "search" and r["config"] == c]) for c in ("c00", h)}
            runs.append(dict(agent=ag, block=b, selected=h, c00=np.mean(list(S["c00"].values())), gain=d.mean(), better=int((d > 0).sum()), worse=int((d < 0).sum()), worst=d.min(), sd=d.std(ddof=1),
                L_bet=L[k], L_kl=C.L_kl(d, 4), L_eb=C.L_eb(d, 4), prod_bits=C.prod_bits(d), L_t=C.L_t(d, 4), t_bits=C.t_bits(d), n10=n10, n01=n01, L_mc=C.L_mc(n10, n01, 960, 4), L_dp=C.L_dp(n10, n01, 960, 4),
                runner_up=cids[ru], ru_gap=(D[k] - D[ru]).mean(), ru_L8=Lr, sealed_gain=z.mean(), sealed_L0=C.L_bet(z, 0), sealed_t0=C.L_t(z, 0), tok_c00=pt["c00"], tok_sel=pt[h]))
            rng = np.random.default_rng(1000 * list(AG).index(ag) + b)
            for n in NS:
                for r in range(1 if n == 240 else REPS):
                    ix = np.sort(rng.choice(240, n, replace=False)) if n < 240 else np.arange(240); X = D[:, ix]
                    with np.errstate(all="ignore"): tb = [C.t_bits(x) if x.std() > 0 else 0.0 for x in X]
                    subs.append(dict(agent=ag, block=b, n=n, rep=r, bet=bool(bet_rejects_zero(X, 4, 50, rng).any()), t=max(tb) >= NEED, product=max(C.prod_bits(x) for x in X) >= NEED, best_gain=X.mean(1).max()))
    A = pd.DataFrame(runs); B = pd.DataFrame(subs); A.to_csv(f"{R}/r6_runs.csv", index=False); B.to_csv(f"{R}/r6_subsets.csv", index=False)
    J = dict(n_runs=len(A), P1_threshold=P1, P1_count=int((A.L_bet > 0).sum()), P1_met=bool((A.L_bet > 0).sum() >= P1),
        S1=dict(kl=int((A.L_kl > 0).sum()), eb=int((A.L_eb > 0).sum()), betting=int((A.L_bet > 0).sum()), product=int((A.prod_bits >= NEED).sum()), t=int((A.t_bits >= NEED).sum())),
        S2=B.groupby(["agent", "n"])[["bet", "product", "t"]].mean().round(3).reset_index().to_dict("records"),
        S3=dict(sealed_ge_bound=int((A.sealed_gain >= A.L_bet).sum()), sealed_cert0=int((A.sealed_L0 > 0).sum())), S4=dict(mcnemar=int((A.L_mc > 0).sum()), discordant=int((A.L_dp > 0).sum())), S5=int((A.ru_L8 > 0).sum()),
        S6=A.groupby("agent")[["tok_c00", "tok_sel"]].mean().round(0).to_dict("index"))
    json.dump(J, open(f"{R}/r6_summary.json", "w"), indent=1); print(json.dumps(J, indent=1))
    p = lambda x: f"{100 * x:+.1f}".replace("-", "$-$"); L1 = []
    for r in A.itertuples():
        L1.append(" & ".join([AG[r.agent], str(r.block), r.selected, f"{100 * r.c00:.1f}", p(r.gain), f"{r.better}/{r.worse}", p(r.L_bet), p(r.L_kl), p(r.L_eb), f"{r.prod_bits:.1f}", f"{r.t_bits:.1f}", f"{r.n10}/{r.n01}", p(r.L_mc), p(r.L_dp), p(r.sealed_gain), p(r.sealed_L0), r.runner_up, p(r.ru_gap), p(r.ru_L8)]) + r" \\")
    open(f"{R}/table_r6_runs.tex", "w").write("\n".join(L1) + "\n"); L2 = []
    for ag in AG:
        g = B[B.agent == ag]
        for col, nm in (("bet", "betting"), ("product", "product bet"), ("t", "$t$-test")):
            if len(g): L2.append((AG[ag] if col == "bet" else "") + f" & {nm} & " + " & ".join(f"{100 * g[g.n == n][col].mean():.0f}" for n in NS) + r" \\")
    open(f"{R}/table_r6_subsets.tex", "w").write("\n".join(L2) + "\n")
if __name__ == "__main__": main()
