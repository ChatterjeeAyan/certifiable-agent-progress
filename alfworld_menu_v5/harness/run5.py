"""Study A5 driver. Talks to a vLLM OpenAI-compatible server (raw /v1/completions, manual ChatML).

  python harness/run5.py search --agent qwen7b --seed 0 --url http://localhost:8000 --model NAME
  python harness/run5.py select --agent qwen7b --seed 0
  python harness/run5.py sealed --agent qwen7b --seed 0 --url ... --model NAME
  python harness/run5.py pilot  --agent qwen7b --url ... --model NAME

Episodes are appended to results/episodes/{agent}_s{seed}.jsonl (resumable: finished (config, task) pairs are skipped).
SEALED tasks are refused unless results/selections_a5.jsonl already holds this run's selection.
"""
import argparse, hashlib, json, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import menu5 as M

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("ALFWORLD_DATA", "alfworld_data")
SEL_PATH = os.path.join(HERE, "results", "selections_a5.jsonl")
_G = {}


class Overflow(Exception):
    pass


def ep_path(agent, seed):
    return os.path.join(HERE, "results", "episodes", f"{agent}_s{seed}.jsonl")


def load_jsonl(p):
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # torn last line after a kill
    return out


def _init(url, model, bank):
    import requests
    _G.update(url=url.rstrip("/") + "/v1/completions", model=model, bank=bank, sess=requests.Session())


def complete(prompt, seed):
    body = dict(model=_G["model"], prompt=prompt, max_tokens=160, temperature=0.0, seed=seed,
                stop=["<|im_end|>", "<|endoftext|>"], skip_special_tokens=True)
    for attempt in range(8):
        try:
            r = _G["sess"].post(_G["url"], json=body, timeout=600)
            if r.status_code == 400:  # context overflow: not retryable
                raise Overflow(r.text[:200])
            r.raise_for_status()
            j = r.json()
            return j["choices"][0]["text"], j["usage"]["prompt_tokens"], j["usage"]["completion_tokens"], j["choices"][0].get("finish_reason")
        except Overflow:
            raise
        except Exception as e:  # server busy / restarting
            if attempt == 7:
                raise
            time.sleep(5 * (attempt + 1))


def run_episode(job):
    from alfenv import AlfEnv, normalize_action
    cfg, task, tag = job
    seed = int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
    env = AlfEnv(os.path.join(DATA, "json_2.1.1", task["game"]))
    t0 = time.time()
    try:
        obs = env.reset()
        prompt = M.episode_prefix(cfg, obs, task["task_type"], _G["bank"], env.admissible)
        actions, won, ptok, ctok, overflow = [], False, 0, 0, False
        for step in range(M.MAX_STEPS):
            try:
                text, p, c, fin = complete(prompt, seed + step)
            except Overflow:
                overflow = True
                break
            ptok += p; ctok += c
            act = normalize_action(text)
            actions.append(act)
            obs, won, done = env.step(act)
            if won or done:
                break
            prompt += text + M.next_turn(obs, cfg, env.admissible)
    finally:
        env.close()
    return dict(config=cfg["cid"], task_id=task["task_id"], scene=task["scene"], task_type=task["task_type"],
                split=task["split"], success=int(won), steps=len(actions), prompt_tokens=ptok, completion_tokens=ctok,
                overflow=overflow, actions=actions, wall_s=round(time.time() - t0, 2), tag=tag)


def run_jobs(a, jobs, out):
    # Workers are recycled every A5_MAXTASKS episodes: TextWorld's PDDL env loads a 44 MB copy of libdownward.so from a
    # temporary directory and never unloads it, so a long-lived worker holds deleted copies on the temp filesystem
    # (deviation 2026-12-14b; does not change any episode).
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = {(e["config"], e["task_id"]) for e in load_jsonl(out)}
    jobs = [j for j in jobs if (j[0]["cid"], j[1]["task_id"]) not in done]
    print(f"[{time.strftime('%H:%M:%S')}] {len(jobs)} episodes to run -> {out}", flush=True)
    bank = json.load(open(os.path.join(HERE, "data", "demo_bank.json")))
    t0, n, succ = time.time(), 0, 0
    with Pool(a.workers, initializer=_init, initargs=(a.url, a.model, bank),
              maxtasksperchild=int(os.environ.get("A5_MAXTASKS", "10"))) as P, open(out, "a") as f:
        for rec in P.imap_unordered(run_episode, jobs, chunksize=1):
            rec.update(agent=a.agent, seed=a.seed)
            f.write(json.dumps(rec) + "\n"); f.flush()
            n += 1; succ += rec["success"]
            if n % 100 == 0 or n == len(jobs):
                dt = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(jobs)} eps, {n/dt*3600:.0f} eps/h, success so far {succ/n:.3f}", flush=True)


def pool(seed):
    return json.load(open(os.path.join(HERE, "data", f"pool_a5_s{seed}.json")))


def cmd_search(a):
    tasks = [t for t in pool(a.seed) if t["split"] == "search"]
    # interleave configs and tasks deterministically so partial runs stay balanced
    jobs = [(c, t, f"a5|{a.agent}|s{a.seed}|{c['cid']}|{t['task_id']}") for t in tasks for c in M.CONFIGS]
    jobs.sort(key=lambda j: hashlib.sha256(j[2].encode()).hexdigest())
    run_jobs(a, jobs, ep_path(a.agent, a.seed))


def cmd_select(a):
    import certs5
    eps = [e for e in load_jsonl(ep_path(a.agent, a.seed)) if e["split"] == "search"]
    n_exp = 16 * sum(t["split"] == "search" for t in pool(a.seed))
    have = {(e["config"], e["task_id"]) for e in eps}
    assert len(have) == n_exp, f"search incomplete: {len(have)}/{n_exp}"
    sel = certs5.select(eps)
    raw = open(ep_path(a.agent, a.seed), "rb").read()
    sel.update(agent=a.agent, seed=a.seed, time_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
               search_file_sha256=hashlib.sha256(raw).hexdigest())
    prev = [s for s in load_jsonl(SEL_PATH) if s["agent"] == a.agent and s["seed"] == a.seed]
    if prev:
        print("selection already frozen:", prev[0]["selected"]); return
    with open(SEL_PATH, "a") as f:
        f.write(json.dumps(sel) + "\n")
    print(json.dumps({k: sel[k] for k in ("agent", "seed", "selected", "L_env_bet", "time_utc")}))


def cmd_sealed(a):
    sel = [s for s in load_jsonl(SEL_PATH) if s["agent"] == a.agent and s["seed"] == a.seed]
    assert sel, "no frozen selection for this run: refusing to touch SEALED tasks"
    chosen = sorted({sel[0]["selected"], "c00"})
    cfgs = [c for c in M.CONFIGS if c["cid"] in chosen]
    tasks = [t for t in pool(a.seed) if t["split"] == "sealed"]
    jobs = [(c, t, f"a5|{a.agent}|s{a.seed}|{c['cid']}|{t['task_id']}") for t in tasks for c in cfgs]
    run_jobs(a, jobs, ep_path(a.agent, a.seed))


def cmd_pilot(a):
    tasks = json.load(open(os.path.join(HERE, "data", "pool_a5_pilot.json")))[: a.pilot_tasks]
    cfgs = [M.CONFIGS[i] for i in (0, 15, 4, 6)]
    jobs = [(c, t, f"a5pilot|{a.agent}|{c['cid']}|{t['task_id']}") for t in tasks for c in cfgs]
    run_jobs(a, jobs, os.path.join(HERE, "results", "pilot", f"{a.agent}.jsonl"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["search", "select", "sealed", "pilot"])
    p.add_argument("--agent", required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--url", default="http://localhost:8000"); p.add_argument("--model", default="agent")
    p.add_argument("--workers", type=int, default=48); p.add_argument("--pilot_tasks", type=int, default=24)
    a = p.parse_args()
    dict(search=cmd_search, select=cmd_select, sealed=cmd_sealed, pilot=cmd_pilot)[a.cmd](a)
