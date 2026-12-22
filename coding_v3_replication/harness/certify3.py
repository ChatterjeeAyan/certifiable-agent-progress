"""v3 selection rules and certificates (pre-registered in prereg/preregistration_v3.md).
PRIMARY certificate: exact conditional McNemar magnitude bound (certs.mcnemar_gain_lower) on the paired task-level gain
p10 - p01 of a hypothesis h over the default h0, at level a = delta * 2^-b(h), delta = 0.05 (one-sided).
Secondary: exact discordant-pair (certs.disc_pair_lower, the v2 primary) and split-kl.
Selections use the SEARCH split only.
"""
import json, os, math
import numpy as np
import certs as C
import agent3 as G

DELTA = 0.05

def _vec(rows, hid, tids):
    d = {r["task_id"]: int(r["passed"]) for r in rows if r["hid"] == hid}
    return np.array([d[t] for t in tids], dtype=int)

def mcn(xh, x0, b):
    return C.mcnemar_gain_lower(xh, x0, DELTA * 2.0 ** (-b))

def load_bits(path="data/lm_bits_7b.jsonl"):
    d = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); d[r["id"]] = r["bits"]
    return d

def select_run(rows, scaff, tagm, bits_path="data/lm_bits_7b.jsonl"):
    rows = [r for r in rows if r.get("phase", "search") == "search"]
    tids = sorted({r["task_id"] for r in rows if r["hid"] == G.DEFAULT_CID})
    split = {r["task_id"]: r.get("split") for r in rows}
    if any(v is None for v in split.values()):
        import json as _j
        T = {t["task_id"]: t for t in _j.load(open("data/tasks.json"))}
        split = {t: T[t]["split"] for t in tids}
    x0 = _vec(rows, G.DEFAULT_CID, tids)
    cids = [c["cid"] for c in G.configs()]
    S = {c: _vec(rows, c, tids) for c in cids}
    # arm 2: certification-aware structured (primary): argmax McNemar LB at b = 4; ties -> config order
    lb = {c: mcn(S[c], x0, G.B_STRUCT) for c in cids}
    arm2 = max(cids, key=lambda c: (lb[c], -cids.index(c)))
    # arm 3: empirical best structured
    arm3 = max(cids, key=lambda c: (S[c].mean(), -cids.index(c)))
    # free text
    bits = load_bits(bits_path)
    fh = [s["hid"] for s in scaff]
    F = {h: _vec(rows, h, tids) for h in fh}
    fb = {h: bits[f"{tagm}|{h}"] for h in fh}
    arm4 = max(fh, key=lambda h: (F[h].mean(), -fh.index(h)))
    arm5 = max(fh, key=lambda h: (mcn(F[h], x0, fb[h]), -fh.index(h)))
    # arm 6: 50/50 holdout -- select on split A by empirical gain, certify on split B at b = 0
    A_idx = np.array([split[t] == "A" for t in tids])
    arm6s = max(cids, key=lambda c: (S[c][A_idx].mean(), -cids.index(c)))
    arm6f = max(fh, key=lambda h: (F[h][A_idx].mean(), -fh.index(h)))
    return {"arm2_struct_ca": arm2, "arm3_struct_emp": arm3, "arm4_free_emp": arm4, "arm5_free_ca": arm5,
            "arm6_holdout_struct": arm6s, "arm6_holdout_free": arm6f,
            "fresh_freetext": sorted({arm4, arm5, arm6f}), "N_search": len(tids)}
