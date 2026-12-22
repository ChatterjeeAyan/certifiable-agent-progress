"""Certification analysis of the positive-method experiment (pre-registered arms, prereg/preregistration.md).
Input: data/episodes.parquet (one row per model x seed x task x hypothesis), data/freetext_scaffolds.jsonl (with bits).
Output: results/certification_results_v2.csv (+ helper tables).
"""
import json, math, hashlib, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certs as C

DELTA = 0.05
K = 12; B_STRUCT = math.log2(K); B_MIX_STRUCT = math.log2(2 * K)
DEFAULT = "s_r0_e0_f0"

def load(ep_path="data/episodes.parquet", sc_path="data/freetext_scaffolds.jsonl", tasks_path="data/tasks.json"):
    ep = pd.read_parquet(ep_path)
    sc = pd.DataFrame([json.loads(l) for l in open(sc_path)]) if os.path.exists(sc_path) else pd.DataFrame()
    T = pd.DataFrame(json.load(open(tasks_path)))[["task_id", "source", "family_topic", "family_fine", "split"]]
    fams = sorted(T.family_fine.unique(), key=lambda f: hashlib.sha256(f.encode()).hexdigest())
    envsplit = {f: ("A" if i % 2 == 0 else "B") for i, f in enumerate(fams)}
    T["env_split"] = T.family_fine.map(envsplit)
    return ep, sc, T

def matrix(ep, T, model, seed):
    """X[h] = outcome vector over tasks in T order."""
    d = ep[(ep.model == model) & (ep.seed == seed)]
    piv = d.pivot_table(index="task_id", columns="hid", values="passed", aggfunc="first")
    piv = piv.reindex(T.task_id)
    return piv

def fam_diffs(xh, x0, fam):
    df = pd.DataFrame({"d": np.asarray(xh, float) - np.asarray(x0, float), "f": fam})
    return df.groupby("f").d.mean().values

def fam_means(x, fam):
    return pd.DataFrame({"x": np.asarray(x, float), "f": fam}).groupby("f").x.mean().values

def certify_h(xh, x0, bits, T, mask=None):
    """All certificates for one hypothesis at prior mass 2^-bits (optionally on a task subset)."""
    m = np.ones(len(xh), bool) if mask is None else mask
    a = DELTA * 2.0 ** (-bits)
    xh_, x0_ = np.asarray(xh)[m], np.asarray(x0)[m]
    out = dict(bits=bits, N=int(m.sum()), succ=float(xh_.mean()), succ0=float(x0_.mean()), gain=float(xh_.mean() - x0_.mean()),
               n10=int(((xh_ == 1) & (x0_ == 0)).sum()), n01=int(((xh_ == 0) & (x0_ == 1)).sum()),
               lcb_succ_task=C.cp_lower(int(xh_.sum()), len(xh_), a),
               lcb_gain_task_disc=C.disc_pair_lower(xh_, x0_, a),
               lcb_gain_task_splitkl=C.splitkl_gain_lower(xh_, x0_, a),
               lcb_gain_task_kl=C.klpaired_lower(xh_ - x0_, a),
               theta_lower_sign=C.sign_theta_lower(xh_, x0_, a),
               lcb_gain_task_mcnemar_posthoc=C.mcnemar_gain_lower(xh_, x0_, a))
    for fname in ("family_topic", "family_fine"):
        fam = T[fname].values[m]
        D = fam_diffs(xh_, x0_, fam); mu = fam_means(xh_, fam)
        tag = "topic" if fname == "family_topic" else "fine"
        out[f"n_env_{tag}"] = len(D); out[f"gain_env_{tag}"] = float(D.mean())
        out[f"lcb_gain_env_{tag}_kl"] = C.klpaired_lower(D, a)
        out[f"lcb_gain_env_{tag}_bet"] = C.betting_paired_lower(D, a)
        out[f"lcb_succ_env_{tag}_kl"] = C.kl_mean_lower(mu, a)
    return out

def run_arms(X, sc_ms, T, bits_lm_struct):
    """X: pivot (tasks x hid). sc_ms: free-text scaffolds for this model/seed (hid, bits). Returns list of arm rows."""
    x0 = X[DEFAULT].values.astype(int)
    S = [c for c in X.columns if c.startswith("s_")]
    F = [h for h in sc_ms.hid if h in X.columns]
    fb = dict(zip(sc_ms.hid, sc_ms.bits))
    rows = []
    def add(arm, h, bits, mask=None, sel_note=""):
        r = certify_h(X[h].values.astype(int), x0, bits, T, mask); r.update(arm=arm, hid=h, selection=sel_note); rows.append(r)
    # 1 default
    add("default", DEFAULT, 0.0)
    # 2 structured certification-aware (task-level disc certificate); also env-level aware variants
    cs = {h: C.disc_pair_lower(X[h].values.astype(int), x0, DELTA * 2 ** -B_STRUCT) for h in S}
    h2 = max(cs, key=cs.get); add("structured_cert_aware", h2, B_STRUCT, sel_note="argmax task disc LCB")
    # 3 structured empirical-best
    eg = {h: X[h].mean() for h in S}; h3 = max(eg, key=eg.get); add("structured_emp_best", h3, B_STRUCT, sel_note="argmax empirical success")
    # 7 same configuration priced under the LM prior
    add("structured_cert_aware_LMprice", h2, bits_lm_struct[h2], sel_note="arm-2 config at its LM-prior bits")
    # mixture prior: union of structured (log2 24) and free text (b+1)
    if F:
        # 4 free-text empirical best
        ef = {h: X[h].mean() for h in F}; h4 = max(ef, key=ef.get); add("freetext_emp_best", h4, fb[h4], sel_note="argmax empirical success")
        # 5 free-text certification-aware
        cf = {h: C.disc_pair_lower(X[h].values.astype(int), x0, DELTA * 2 ** -fb[h]) for h in F}
        h5 = max(cf, key=cf.get); add("freetext_cert_aware", h5, fb[h5], sel_note="argmax task disc LCB at b(h)")
        cm = {h: C.disc_pair_lower(X[h].values.astype(int), x0, DELTA * 2 ** -B_MIX_STRUCT) for h in S}
        cm.update({h: C.disc_pair_lower(X[h].values.astype(int), x0, DELTA * 2 ** -(fb[h] + 1)) for h in F})
        hm = max(cm, key=cm.get); add("mixture_cert_aware", hm, B_MIX_STRUCT if hm in S else fb[hm] + 1, sel_note="argmax over union, mixture prior")
    # 6 holdout: select on A by empirical gain, certify on B at 0 bits
    A = (T.split == "A").values; Bm = ~A
    gA = {h: X[h].values[A].mean() for h in S}; hA = max(gA, key=gA.get)
    add("holdout_structured", hA, 0.0, mask=Bm, sel_note="argmax empirical success on split A; certified on B")
    if F:
        gAf = {h: X[h].values[A].mean() for h in F}; hAf = max(gAf, key=gAf.get)
        add("holdout_freetext", hAf, 0.0, mask=Bm, sel_note="argmax empirical success on split A; certified on B")
    # env holdout (fine families split)
    EA = (T.env_split == "A").values
    gE = {h: X[h].values[EA].mean() for h in S}; hE = max(gE, key=gE.get)
    add("env_holdout_structured", hE, 0.0, mask=~EA, sel_note="argmax on fine-family split A_env; certified on B_env")
    return rows

def frontier(X, h, T, bits_grid):
    x0 = X[DEFAULT].values.astype(int); xh = X[h].values.astype(int)
    return [dict(bits=b, lcb_gain_task_disc=C.disc_pair_lower(xh, x0, DELTA * 2 ** -b),
                 lcb_gain_task_splitkl=C.splitkl_gain_lower(xh, x0, DELTA * 2 ** -b),
                 lcb_gain_task_mcnemar_posthoc=C.mcnemar_gain_lower(xh, x0, DELTA * 2 ** -b)) for b in bits_grid]
