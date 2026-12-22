"""Build the ALFWorld task pool (two-stage: all train scenes x up to M games/scene)
and an expert demonstration bank from the valid_unseen split (disjoint scenes)."""
import glob, json, os, random, re, sys
from collections import defaultdict
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos, AlfredExpert, AlfredExpertType

DATA = os.environ.get("ALFWORLD_DATA", "alfworld_data")
TYPES = ["pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
         "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place"]

def parse(path):
    d = path.split("/")[-3]
    parts = d.split("-")
    return dict(task_type=parts[0], scene=int(parts[-1]), game=path)

def build_pool(m_per_scene=5, seed=0):
    games = sorted(glob.glob(f"{DATA}/json_2.1.1/train/*/*/game.tw-pddl"))
    by_scene = defaultdict(list)
    for g in games:
        by_scene[parse(g)["scene"]].append(g)
    rng = random.Random(seed)
    pool = []
    for s in sorted(by_scene):
        gs = sorted(by_scene[s]); rng.shuffle(gs)
        for g in gs[:m_per_scene]:
            r = parse(g); r["task_id"] = f"s{s:03d}_" + os.path.basename(os.path.dirname(os.path.dirname(g)))[:60] + "_" + os.path.basename(os.path.dirname(g))[-6:]
            pool.append(r)
    return pool, {s: len(v) for s, v in by_scene.items()}

def expert_demo(game, max_steps=60):
    infos = textworld.EnvInfos(won=True, admissible_commands=True, policy_commands=True, extras=["gamefile"])
    env = textworld.start(game, request_infos=infos, wrappers=[AlfredDemangler(), AlfredInfos, AlfredExpert])
    env.expert_type = AlfredExpertType.PLANNER
    gs = env.reset()
    obs0 = gs.feedback.split("-= Welcome to TextWorld, ALFRED! =-")[-1].strip()
    steps = []
    for _ in range(max_steps):
        plan = gs["extra.expert_plan"] if "extra.expert_plan" in gs else gs.policy_commands
        if not plan: break
        a = plan[0]
        gs, r, done = env.step(a)
        steps.append((a, gs.feedback.strip()))
        if gs.won: break
    return dict(game=game, task_type=parse(game)["task_type"], scene=parse(game)["scene"], init=obs0, steps=steps, won=bool(gs.won))

if __name__ == "__main__":
    pool, counts = build_pool()
    os.makedirs("data", exist_ok=True)
    json.dump(pool, open("data/task_pool.json", "w"), indent=0)
    print("pool", len(pool), "scenes", len(counts), "min/max games per scene", min(counts.values()), max(counts.values()))
    from collections import Counter
    print(Counter(p["task_type"] for p in pool))
    # demo bank: 2 per task type from valid_unseen (scenes disjoint from train)
    vg = sorted(glob.glob(f"{DATA}/json_2.1.1/valid_unseen/*/*/game.tw-pddl"))
    rng = random.Random(1); rng.shuffle(vg)
    bank = []
    for t in TYPES:
        got = 0
        for g in vg:
            if parse(g)["task_type"] != t: continue
            d = expert_demo(g)
            if d["won"] and len(d["steps"]) <= 25:
                bank.append(d); got += 1
            if got == 2: break
    json.dump(bank, open("data/demo_bank.json", "w"), indent=1)
    print("demos", [(d["task_type"], d["scene"], len(d["steps"])) for d in bank])
