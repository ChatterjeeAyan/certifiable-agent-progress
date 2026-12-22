"""Exploratory (not pre-registered): how many scenes would the selection rule need to certify at 4 bits?

For each run, resample the 72 search scenes with replacement to n' scenes, re-apply the pre-registered selection rule
(largest environment-level betting bound over c00 at 4 bits) and record whether the selected bound is positive.
Resampled scenes are copies of observed ones, so this extrapolates the observed per-scene gains; it is not evidence
about new scenes.
Writes results/a5_explore_scenes_needed.csv.
Usage: python harness/explore_scenes_needed5.py [--agents qwen32b] [--ns 72,144,216,288] [--draws 30]
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certs5 as C

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
DELTA = 0.05


def per_scene(S, scene):
    tasks = sorted(S["c00"])
    keys, z0 = C.scene_means(S["c00"], scene, tasks)
    Z = {c: C.scene_means(S[c], scene, tasks)[1] for c in C.CIDS}
    return keys, Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="qwen32b")
    ap.add_argument("--ns", default="72,144,216,288")
    ap.add_argument("--draws", type=int, default=30)
    a = ap.parse_args()
    ns = [int(x) for x in a.ns.split(",")]
    rows = []
    for agent in a.agents.split(","):
        for f in sorted(glob.glob(os.path.join(R, "episodes", f"{agent}_s*.jsonl"))):
            seed = int(f.rsplit("_s", 1)[1].split(".")[0])
            eps = [json.loads(l) for l in open(f) if l.strip()]
            S, scene = C.matrices(eps, "search")
            keys, Z = per_scene(S, scene)
            for n in ns:
                for d in range(a.draws):
                    rs = np.random.default_rng(int(hashlib.sha256(f"a5need|{agent}|{seed}|{n}|{d}".encode()).hexdigest()[:8], 16))
                    idx = rs.integers(0, len(keys), n)
                    best = None
                    for c in C.CIDS[1:]:
                        e = C.cb.paired_env_bounds(Z[c][idx], Z["c00"][idx], DELTA, C.MENU_BITS, n_perm=50)
                        key = (e["lb_bet"], -C.CIDS.index(c))
                        if best is None or key > best[0]:
                            best = (key, c, e)
                    rows.append(dict(agent=agent, seed=seed, n=n, draw=d, selected=best[1], L_env_bet=best[2]["lb_bet"],
                                     gain_env=best[2]["diff"], certified=best[2]["lb_bet"] > 0))
                    print(agent, seed, n, d, best[1], round(best[2]["lb_bet"], 3), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R, "a5_explore_scenes_needed.csv"), index=False)
    print(df.groupby(["agent", "seed", "n"]).certified.mean().unstack())


if __name__ == "__main__":
    main()
