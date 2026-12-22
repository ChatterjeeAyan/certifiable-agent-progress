"""Study A5: outcome-blind task pools. One pool per seed s in {0,1,2}.

* Environments = the 108 ALFWorld train scenes (TextWorld-PDDL json_2.1.1 games).
* Games not used by the earlier ALFWorld case study (its 539-task pool) come first; previously used games of the
  scene fill in only when a scene has fewer than M unused games.
* Seed s: scenes ordered by sha256("a5scene|s|scene"); the first 72 are SEARCH, the last 36 SEALED.
  In each scene, unused games then used games, each ordered by sha256("a5game|s|relpath"); the first M are used
  (all of them if the scene has fewer than M games).
* Pilot pool: 24 valid_unseen games not used as demonstrations (no pool outcome is seen by the pilot).
Usage: ALFWORLD_DATA=... python harness/prep5.py
"""
import glob, hashlib, json, os
from collections import defaultdict

DATA = os.environ["ALFWORLD_DATA"]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M, N_SEARCH = int(os.environ.get("A5_M", "6")), 72


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def rel(path):
    return path.split("json_2.1.1/")[-1]


def info(path):
    d = path.split("/")[-3]
    return dict(task_type=d.split("-")[0], scene=int(d.split("-")[-1]), game=rel(path))


def main():
    old = json.load(open(os.path.join(HERE, "data", "case_study_pool_539.json")))
    used = {rel(t["game"]) for t in old}
    games = sorted(glob.glob(f"{DATA}/json_2.1.1/train/*/*/game.tw-pddl"))
    by_scene = defaultdict(list)
    for g in games:
        by_scene[info(g)["scene"]].append(g)
    scenes = sorted(by_scene)
    print("train games", len(games), "excluded", len(used), "scenes", len(scenes),
          "min games/scene", min(len(v) for v in by_scene.values()))
    assert len(scenes) == 108
    for s in range(3):
        order = sorted(scenes, key=lambda sc: h(f"a5scene|{s}|{sc}"))
        split = {sc: ("search" if i < N_SEARCH else "sealed") for i, sc in enumerate(order)}
        pool = []
        for sc in scenes:
            gs = sorted(by_scene[sc], key=lambda g: (rel(g) in used, h(f"a5game|{s}|{rel(g)}")))[:M]
            for g in gs:
                r = info(g)
                r["task_id"] = "a5_" + h(r["game"])[:12]
                r["split"] = split[sc]
                r["reused"] = rel(g) in used
                pool.append(r)
        json.dump(pool, open(os.path.join(HERE, "data", f"pool_a5_s{s}.json"), "w"), indent=0)
        ns = sum(t["split"] == "search" for t in pool)
        print(f"seed {s}: M={M} {len(pool)} tasks, search {ns}, sealed {len(pool) - ns}, reused {sum(t['reused'] for t in pool)}")
    bank = json.load(open(os.path.join(HERE, "data", "demo_bank.json")))
    demo_games = {rel(d["game"]) for d in bank}
    vg = sorted(glob.glob(f"{DATA}/json_2.1.1/valid_unseen/*/*/game.tw-pddl"))
    vg = [g for g in vg if rel(g) not in demo_games]
    vg = sorted(vg, key=lambda g: h("a5pilot|" + rel(g)))[:24]
    pilot = [dict(info(g), task_id="pilot_" + h(rel(g))[:10], split="pilot") for g in vg]
    json.dump(pilot, open(os.path.join(HERE, "data", "pool_a5_pilot.json"), "w"), indent=0)
    print("pilot", len(pilot))


if __name__ == "__main__":
    main()
