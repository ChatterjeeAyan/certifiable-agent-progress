"""Pre-registered exploratory analysis S5 (prereg Sec. 6): empirical-best selection; a 36/36 scene-level holdout inside
SEARCH certified at 0 bits; per-knob main effects. Implemented after the runs (it was registered but not coded in
analysis5.py at the freeze); it uses only search-scene episodes and the frozen certificate code.

(a) Empirical best: the non-default configuration with the highest search success (ties to the smaller index), its
    environment-level betting bound and McNemar bound over c00 at the menu price (4 bits).
(b) Holdout: search scenes ordered by sha256("a5s5|seed|scene"); the first 36 select (empirical best over the 15
    non-default configurations), the other 36 certify the selected configuration against c00 at 0 bits.
(c) Main effects: for each knob, mean over search scenes of [success with knob on - success with knob off], averaged
    over the 8 settings of the other knobs (points).
Writes results/a5_s5.csv and results/a5_s5_knobs.csv.
Usage: python harness/s5_exploratory5.py
"""
import glob, hashlib, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certs5 as C

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
NAME = {"qwen7b": "7B", "qwen14b": "14B", "qwen32b": "32B"}
KNOBS = {"examples": 1, "think": 2, "validcmds": 4, "expert": 8}


def main():
    rows, krows = [], []
    for f in sorted(glob.glob(os.path.join(R, "episodes", "*_s*.jsonl"))):
        agent = os.path.basename(f).split("_s")[0]
        seed = int(f.rsplit("_s", 1)[1].split(".")[0])
        eps = [json.loads(l) for l in open(f) if l.strip()]
        S, scene = C.matrices(eps, "search")
        tasks = sorted(set.intersection(*[set(S[c]) for c in C.CIDS]))
        succ = {c: np.mean([S[c][t] for t in tasks]) for c in C.CIDS}
        # (a) empirical best
        eb = max(C.CIDS[1:], key=lambda c: (succ[c], -C.CIDS.index(c)))
        r = C.compare(S, scene, eb)
        # (b) 36/36 holdout inside search
        scenes = sorted(set(scene[t] for t in tasks))
        order = sorted(scenes, key=lambda s: hashlib.sha256(f"a5s5|{seed}|{s}".encode()).hexdigest())
        A, B = set(order[:36]), set(order[36:])
        tA = [t for t in tasks if scene[t] in A]
        hb = max(C.CIDS[1:], key=lambda c: (np.mean([S[c][t] for t in tA]), -C.CIDS.index(c)))
        SB = {c: {t: v for t, v in S[c].items() if scene[t] in B} for c in (hb, "c00")}
        h = C.compare(SB, scene, hb, bits=0.0)
        rows.append(dict(agent=NAME[agent], seed=seed, empirical_best=eb, eb_gain_env=r["gain_env"],
                         eb_L_env_bet_4=r["L_env_bet"], eb_L_task_4=r["L_task_mcnemar"],
                         holdout_selected=hb, holdout_gain_env=h["gain_env"], holdout_L_env_bet_0=h["L_env_bet"],
                         holdout_L_task_0=h["L_task_mcnemar"]))
        # (c) main effects, scene level
        keys = sorted(set(scene[t] for t in tasks))
        Z = {c: C.scene_means({t: S[c][t] for t in tasks}, scene, tasks)[1] for c in C.CIDS}
        for k, bit in KNOBS.items():
            diffs = [Z[C.CIDS[i | bit]] - Z[C.CIDS[i]] for i in range(16) if not i & bit]
            krows.append(dict(agent=NAME[agent], seed=seed, knob=k, effect=100 * float(np.mean(diffs))))
    D = pd.DataFrame(rows); K = pd.DataFrame(krows)
    D.to_csv(os.path.join(R, "a5_s5.csv"), index=False); K.to_csv(os.path.join(R, "a5_s5_knobs.csv"), index=False)
    print(D.round(3).to_string(index=False))
    print(K.pivot_table(index=["agent", "seed"], columns="knob", values="effect").round(1).to_string())


if __name__ == "__main__":
    main()
