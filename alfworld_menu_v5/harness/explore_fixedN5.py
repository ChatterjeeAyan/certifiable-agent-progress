"""Exploratory (not pre-registered): scene subsampling at a fixed number of tasks.

S6 varies the number of scenes n and the number of tasks N together (6 games per scene). Here N = 72 is held fixed:
n scenes x m games per scene with (n, m) in {(12, 6), (24, 3), (36, 2), (72, 1)}. For each run and draw we sample n
search scenes and m games in each, re-apply the pre-registered selection rule (largest environment-level betting
bound over c00 at 4 bits) and record whether the selected bound is positive, together with the task-level McNemar
bound of the selected configuration at 4 bits on the same 72 tasks.
Writes results/a5_explore_fixedN.csv.
Usage: python harness/explore_fixedN5.py [--draws 50]
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certs5 as C

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
DELTA = 0.05
DESIGNS = ((12, 6), (24, 3), (36, 2), (72, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=50)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(R, "episodes", "*_s*.jsonl"))):
        agent = os.path.basename(f).split("_s")[0]
        seed = int(f.rsplit("_s", 1)[1].split(".")[0])
        eps = [json.loads(l) for l in open(f) if l.strip()]
        S, scene = C.matrices(eps, "search")
        if len(S) < len(C.CIDS):
            continue
        tasks = sorted(set.intersection(*[set(S[c]) for c in C.CIDS]))
        by = {}
        for t in tasks:
            by.setdefault(scene[t], []).append(t)
        scenes = sorted(by)
        if len(scenes) < 72:
            continue
        for n, m in DESIGNS:
            for d in range(a.draws):
                rs = np.random.default_rng(int(hashlib.sha256(f"a5fixN|{agent}|{seed}|{n}|{d}".encode()).hexdigest()[:8], 16))
                keep = rs.choice(scenes, n, replace=False)
                ts = []
                for sc in keep:
                    g = by[sc]
                    ts += list(rs.choice(g, min(m, len(g)), replace=False))
                S2 = {c: {t: S[c][t] for t in ts} for c in C.CIDS}
                sc2 = {t: scene[t] for t in ts}
                best = None
                for c in C.CIDS[1:]:
                    _, za = C.scene_means(S2[c], sc2, ts)
                    _, zb = C.scene_means(S2["c00"], sc2, ts)
                    e = C.cb.paired_env_bounds(za, zb, DELTA, C.MENU_BITS, n_perm=50)
                    key = (e["lb_bet"], -C.CIDS.index(c))
                    if best is None or key > best[0]:
                        best = (key, c, e)
                c = best[1]
                ya = np.array([S2[c][t] for t in ts]); yb = np.array([S2["c00"][t] for t in ts])
                n10 = int(((ya == 1) & (yb == 0)).sum()); n01 = int(((ya == 0) & (yb == 1)).sum())
                Lt = C.mcnemar_gain_lower(n10, n01, len(ts), C.MENU_BITS)
                rows.append(dict(agent=agent, seed=seed, n=n, m=m, N=len(ts), draw=d, selected=c,
                                 L_env_bet=best[2]["lb_bet"], gain_env=best[2]["diff"], L_task=Lt,
                                 env_certified=best[2]["lb_bet"] > 0, task_certified=Lt > 0))
            print(agent, seed, n, m, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R, "a5_explore_fixedN.csv"), index=False)
    print(df.groupby(["agent", "n"])[["env_certified", "task_certified"]].mean().unstack())


if __name__ == "__main__":
    main()
