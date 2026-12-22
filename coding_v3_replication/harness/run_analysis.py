"""Assemble episodes, price free-text scaffolds under the LM prior, run all pre-registered arms, write tables.
   python harness/run_analysis.py      (conda 'python' env; LM scoring via the llama.cpp venv)
"""
import glob, json, math, os, subprocess, sys
import numpy as np, pandas as pd
sys.path.insert(0, "harness")
import analysis as AN, certs as C, agent as A

VENV = os.getcwd()  # venv_lcp/ and gguf/ live in this workspace
G7 = f"{VENV}/gguf/Qwen2.5-7B-Instruct-Q4_0.gguf"; G3 = f"{VENV}/gguf/Qwen2.5-3B-Instruct-Q4_0.gguf"
MODEL_LABEL = {"local:qwen2.5-coder-0.5b-instruct-q4_0.gguf": "Coder-0.5B", "local:qwen2.5-coder-1.5b-instruct-q4_0.gguf": "Coder-1.5B",
               "local:qwen2.5-coder-3b-instruct-q4_0.gguf": "Coder-3B"}
os.makedirs("results", exist_ok=True)

def score_bits(sc):
    rows = [{"id": f"{r.model}|{r.seed}|{r.hid}", "text": r.text} for r in sc.itertuples()]
    with open("data/freetext_texts.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    out = {}
    for g, tag in [(G7, "7b"), (G3, "3b")]:
        p = f"data/freetext_bits_{tag}.jsonl"
        subprocess.run([f"{VENV}/venv_lcp/bin/python", "harness/lm_prior.py", g, "data/freetext_texts.jsonl", p], check=True, capture_output=True)
        out[tag] = {json.loads(l)["id"]: json.loads(l) for l in open(p)}
    sc["bits"] = [out["7b"][f"{r.model}|{r.seed}|{r.hid}"]["bits"] for r in sc.itertuples()]
    sc["bits_3b"] = [out["3b"][f"{r.model}|{r.seed}|{r.hid}"]["bits"] for r in sc.itertuples()]
    sc["n_tokens"] = [out["7b"][f"{r.model}|{r.seed}|{r.hid}"]["n_tokens"] for r in sc.itertuples()]
    return sc

def main():
    eps = [f for f in sorted(glob.glob("data/episodes_q*.jsonl")) if "structured" not in f]
    ep = pd.concat([pd.read_json(f, lines=True) for f in eps], ignore_index=True)
    ep.drop(columns=["program"]).to_parquet("data/episodes_all.parquet", index=False)
    sc = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob("data/freetext_scaffolds_q*.jsonl"))], ignore_index=True)
    sc = score_bits(sc); sc.to_csv("results/freetext_scaffolds_priced.csv", index=False)
    _, _, T = AN.load("data/episodes_all.parquet", "/dev/null")
    # re-price the structured configurations with the SAME llama.cpp build used for free text (CPU-only rebuild);
    # the earlier (pre-registration) prices from a Metal build differ by < 1% and are kept in data/structured_bits_7b.jsonl
    for g, tag in [(G7, "7b"), (G3, "3b")]:
        p = f"data/structured_bits_{tag}_cpu.jsonl"
        if not os.path.exists(p):
            subprocess.run([f"{VENV}/venv_lcp/bin/python", "harness/lm_prior.py", g, "data/structured_texts.jsonl", p], check=True, capture_output=True)
    sb = {json.loads(l)["id"]: json.loads(l)["bits"] for l in open("data/structured_bits_7b_cpu.jsonl")}
    arms, perh, front = [], [], []
    for (m, s), d in ep.groupby(["model", "seed"]):
        X = AN.matrix(ep, T, m, s)
        assert X.notna().all().all(), (m, s, X.isna().sum().sum())
        scm = sc[(sc.model == m) & (sc.seed == s)]
        for r in AN.run_arms(X, scm, T, sb):
            r.update(model=MODEL_LABEL.get(m, m), seed=s); arms.append(r)
        x0 = X[AN.DEFAULT].values.astype(int)
        fb = dict(zip(scm.hid, scm.bits))
        for h in X.columns:
            b = AN.B_STRUCT if h.startswith("s_") else fb[h]
            perh.append(dict(model=MODEL_LABEL.get(m, m), seed=s, hid=h, arm="structured" if h.startswith("s_") else "freetext",
                             bits_prior=b, bits_lm=sb.get(h, fb.get(h)), succ=X[h].mean(), gain=X[h].mean() - x0.mean(),
                             n10=int(((X[h].values == 1) & (x0 == 0)).sum()), n01=int(((X[h].values == 0) & (x0 == 1)).sum()),
                             lcb_gain_disc_prior=C.disc_pair_lower(X[h].values.astype(int), x0, AN.DELTA * 2 ** -b),
                             lcb_gain_disc_lm=C.disc_pair_lower(X[h].values.astype(int), x0, AN.DELTA * 2 ** -sb.get(h, fb.get(h))),
                             lcb_gain_disc_b0=C.disc_pair_lower(X[h].values.astype(int), x0, AN.DELTA),
                             lcb_gain_mcn_prior=C.mcnemar_gain_lower(X[h].values.astype(int), x0, AN.DELTA * 2 ** -b),
                             lcb_gain_mcn_lm=C.mcnemar_gain_lower(X[h].values.astype(int), x0, AN.DELTA * 2 ** -sb.get(h, fb.get(h))),
                             text=None if h.startswith("s_") else scm.set_index("hid").text[h]))
        # frontier for the arm-2 selection and the best free-text scaffold
        a2 = [r for r in arms if r["model"] == MODEL_LABEL.get(m, m) and r["seed"] == s and r["arm"] == "structured_cert_aware"][0]["hid"]
        hf = max([h for h in X.columns if not h.startswith("s_")], key=lambda h: X[h].mean())
        for h, lab in [(a2, "structured_cert_aware"), (hf, "freetext_emp_best")]:
            for fr in AN.frontier(X, h, T, list(np.arange(0, 600.1, 1.0))):
                fr.update(model=MODEL_LABEL.get(m, m), seed=s, hid=h, which=lab); front.append(fr)
    A_ = pd.DataFrame(arms); A_.to_csv("results/certification_results_v2.csv", index=False)
    pd.DataFrame(perh).to_csv("results/per_hypothesis_v2.csv", index=False)
    pd.DataFrame(front).to_csv("results/frontier_v2.csv", index=False)
    # pooled-seed analysis (models with >= 2 seeds): per-task mean over seeds, [-1,1] differences
    pooled = []
    for m, d in ep.groupby("model"):
        seeds = sorted(d.seed.unique())
        if len(seeds) < 2: continue
        Xs = [AN.matrix(ep, T, m, s) for s in seeds]
        S = [c for c in Xs[0].columns if c.startswith("s_")]
        Xbar = sum(x[S] for x in Xs) / len(Xs)
        x0 = Xbar[AN.DEFAULT].values
        for h in S:
            D = Xbar[h].values - x0
            for b in (0.0, AN.B_STRUCT):
                pooled.append(dict(model=MODEL_LABEL.get(m, m), n_seeds=len(seeds), hid=h, bits=b, gain=float(D.mean()),
                                   lcb_gain_kl=C.klpaired_lower(D, AN.DELTA * 2 ** -b),
                                   lcb_gain_splitkl=C.kl_inv_lower(float(np.maximum(D, 0).mean()), math.log(2 / (AN.DELTA * 2 ** -b)) / len(D))
                                                    - C.kl_inv_upper(float(np.maximum(-D, 0).mean()), math.log(2 / (AN.DELTA * 2 ** -b)) / len(D))))
    pd.DataFrame(pooled).to_csv("results/pooled_seed_v2.csv", index=False)
    print(A_[["model", "seed", "arm", "hid", "bits", "succ", "gain", "n10", "n01", "lcb_gain_task_disc", "lcb_gain_task_mcnemar_posthoc", "lcb_gain_env_topic_kl", "lcb_gain_env_topic_bet"]].round(4).to_string())

if __name__ == "__main__":
    main()
