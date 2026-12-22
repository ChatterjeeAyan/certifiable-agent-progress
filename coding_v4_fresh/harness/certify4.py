"""v4 selection rules (pre-registered in prereg/preregistration_v4.md). Identical to v3 certify3.select_run except for
file paths and the task file: PRIMARY certificate is the exact conditional McNemar magnitude bound
(certs.mcnemar_gain_lower) on the paired gain of h over the default h0, at level delta * 2^-b(h), delta = 0.05.
Selections use the SEARCH split only.
"""
import json, os
import numpy as np
import certs as C
import agent4 as G

DELTA = 0.05
BITS_PATH = "data/lm_bits_v4.jsonl"
PRIOR = "Qwen2.5-7B-Instruct"


def _vec(rows, hid, tids):
    d = {r["task_id"]: int(r["passed"]) for r in rows if r["hid"] == hid}
    return np.array([d[t] for t in tids], dtype=int)


def mcn(xh, x0, b):
    return C.mcnemar_gain_lower(xh, x0, DELTA * 2.0 ** (-b))


def load_bits(path=BITS_PATH, model=PRIOR, condition="meta"):
    d = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if r["model"] == model and r["condition"] == condition: d[r["id"]] = r["bits"]
    return d


def select_run(rows, scaff, tagm, bits_path=BITS_PATH):
    rows = [r for r in rows if r.get("phase", "search") == "search"]
    tids = sorted({r["task_id"] for r in rows if r["hid"] == G.DEFAULT_CID})
    T = {t["task_id"]: t for t in json.load(open(os.environ.get("CAP_TASKS", "data/tasks_v4.json").split(":")[0]))}
    split = {t: T[t]["split"] for t in tids}
    x0 = _vec(rows, G.DEFAULT_CID, tids)
    cids = [c["cid"] for c in G.configs()]
    S = {c: _vec(rows, c, tids) for c in cids}
    lb = {c: mcn(S[c], x0, G.B_STRUCT) for c in cids}
    arm2 = max(cids, key=lambda c: (lb[c], -cids.index(c)))
    arm3 = max(cids, key=lambda c: (S[c].mean(), -cids.index(c)))
    bits = load_bits(bits_path)
    fh = [s["hid"] for s in scaff]
    F = {h: _vec(rows, h, tids) for h in fh}
    fb = {h: bits[f"{tagm}|{h}"] for h in fh}
    arm4 = max(fh, key=lambda h: (F[h].mean(), -fh.index(h)))
    arm5 = max(fh, key=lambda h: (mcn(F[h], x0, fb[h]), -fh.index(h)))
    A_idx = np.array([split[t] == "A" for t in tids])
    arm6s = max(cids, key=lambda c: (S[c][A_idx].mean(), -cids.index(c)))
    arm6f = max(fh, key=lambda h: (F[h][A_idx].mean(), -fh.index(h)))
    return {"arm2_struct_ca": arm2, "arm3_struct_emp": arm3, "arm4_free_emp": arm4, "arm5_free_ca": arm5,
            "arm6_holdout_struct": arm6s, "arm6_holdout_free": arm6f,
            "fresh_freetext": sorted({arm4, arm5, arm6f}), "N_search": len(tids)}
