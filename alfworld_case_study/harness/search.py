"""Driver: pilot / splits / propose / evaluate.
Usage (run from the project root, with ALFWORLD_DATA set):
  python harness/search.py pilot --model models/X
  python harness/search.py splits
  python harness/search.py propose --model models/X --round 1 --n 8
  python harness/search.py evaluate --model models/X --ids all --concurrency 16
"""
import argparse, json, os, random, sys, time, math
sys.path.insert(0, os.path.dirname(__file__))
import scaffold as S

DATA = "data"
SC_PATH = f"{DATA}/scaffolds.jsonl"
EP_PATH = f"{DATA}/episodes.jsonl"

HUMAN_REACT = """REASONING: on
EXAMPLES: 2
STRATEGY:
First identify the target object, any required treatment (clean, heat, cool, or examine under a lamp) and the destination. Search likely receptacles one at a time: go to each, open it if it is closed, and read what is inside. When you see the target object, take it. Apply the treatment with the sink basin, microwave or fridge, then go to the destination and move the object there. For two objects, repeat the search for the second one. Never repeat a command that returned "Nothing happens."; try a different command instead."""

def load_jsonl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

def cmd_splits(a):
    pool = json.load(open(f"{DATA}/task_pool.json"))
    rng = random.Random(2027)
    scenes = sorted({t["scene"] for t in pool}); rng.shuffle(scenes)
    A_s = set(scenes[: len(scenes) // 2])
    task_A = {}
    for s in sorted({t["scene"] for t in pool}):
        ids = sorted(t["task_id"] for t in pool if t["scene"] == s); rng.shuffle(ids)
        k = len(ids) // 2 + (rng.random() < 0.5 if len(ids) % 2 else 0)
        for i, tid in enumerate(ids): task_A[tid] = i < k
    out = {t["task_id"]: dict(scene_split="A" if t["scene"] in A_s else "B",
                              task_split="A" if task_A[t["task_id"]] else "B") for t in pool}
    json.dump(out, open(f"{DATA}/splits.json", "w"), indent=0)
    from collections import Counter
    print(Counter((v["scene_split"], v["task_split"]) for v in out.values()))

def get_engine(a):
    from engine import Engine
    return Engine(a.model, max_tokens=a.max_tokens, batch=a.concurrency)

def score_text(E, text_tokens):
    pre = E.encode(S.meta_prefix(S.META_PROMPT, E.assistant_prefix))
    nats, per = E.logprob(pre, list(text_tokens) + [E.im_end])
    return -nats / math.log(2), len(text_tokens) + 1

def add_scaffold(E, sid, text, tokens, rnd, origin, extra=None):
    bits, ntok = score_text(E, tokens)
    rec = dict(scaffold_id=sid, round=rnd, origin=origin, text=text, n_tokens=ntok, bits=bits,
               parsed=S.parse_scaffold(text), model=os.path.basename(E.path), **(extra or {}))
    with open(SC_PATH, "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"{sid}: bits={bits:.1f} ntok={ntok} r={rec['parsed']['reasoning']} ex={rec['parsed']['examples']} valid={rec['parsed']['valid']}", flush=True)
    return rec

def feedback_prompt(scs, eps, splits, top=4):
    fb = {s: [] for s in scs}
    for e in eps:
        sp = splits.get(e["task_id"])
        if sp is None: continue  # episode on a task outside the (reduced) main pool
        if sp["scene_split"] == "A" and sp["task_split"] == "A" and e["scaffold_id"] in fb:
            fb[e["scaffold_id"]].append(e["success"])
    rows = sorted(((sum(v) / len(v), len(v), s) for s, v in fb.items() if v), reverse=True)
    lines = []
    for rate, n, s in rows[:top] + rows[-1:]:
        lines.append(f"Configuration (success rate {rate:.2f} on {n} development episodes):\n{scs[s]['text']}")
    return (S.META_PROMPT + "\n\nConfigurations tried so far, with their success rates on development episodes:\n\n"
            + "\n\n".join(lines) + "\n\nWrite one new configuration that is likely to achieve a higher success rate than all of these, in exactly the same format. Write nothing else.")

def cmd_propose(a):
    E = get_engine(a)
    have = {s["scaffold_id"]: s for s in load_jsonl(SC_PATH)}
    if "h000_baseline" not in have:
        add_scaffold(E, "h000_baseline", S.DEFAULT_BASELINE, E.encode(S.DEFAULT_BASELINE), 0, "fixed_baseline")
    if "h001_human" not in have:
        add_scaffold(E, "h001_human", HUMAN_REACT, E.encode(HUMAN_REACT), 0, "fixed_human")
    have = {s["scaffold_id"]: s for s in load_jsonl(SC_PATH)}
    if a.round == 1:
        prompt = S.meta_prefix(S.META_PROMPT, E.assistant_prefix)
    else:
        splits = json.load(open(f"{DATA}/splits.json"))
        prompt = S.meta_prefix(feedback_prompt(have, load_jsonl(EP_PATH), splits), E.assistant_prefix)
        open(f"{DATA}/feedback_prompt_round{a.round}.txt", "w").write(prompt)
    ptoks = E.encode(prompt)
    got, tries, rejected = 0, 0, []
    seen = {s["text"] for s in have.values()}
    idx = len(have)
    while got < a.n and tries < 6:
        samples = E.sample(ptoks, n=max(a.n - got, 4) + 2, temp=1.0, max_tokens=400, seed=1000 * a.round + tries)
        tries += 1
        for toks, fin in samples:
            if got >= a.n: break
            t = toks[:-1] if (fin == "stop") else toks
            text = E.tok.decode(t).strip()
            p = S.parse_scaffold(text)
            if fin != "stop" or not p["valid"] or text in seen:
                rejected.append(dict(reason=fin if fin != "stop" else ("dup" if text in seen else "format"), text=text)); continue
            # code length is computed for the exact sampled token sequence under the FIXED round-0 meta prompt
            add_scaffold(E, f"h{idx:03d}_r{a.round}", text, t, a.round, "llm_proposal",
                         dict(proposal_prompt_round=a.round, sample_tokens=len(t)))
            seen.add(text); idx += 1; got += 1
    with open(f"{DATA}/rejected_proposals.jsonl", "a") as f:
        for r in rejected: f.write(json.dumps(dict(round=a.round, **r)) + "\n")
    print("accepted", got, "rejected", len(rejected))

def cmd_evaluate(a):
    from engine import run_episodes
    E = get_engine(a)
    pool = json.load(open(f"{DATA}/task_pool.json"))
    if a.max_tasks: pool = pool[: a.max_tasks]
    bank = json.load(open(f"{DATA}/demo_bank.json"))
    scs = load_jsonl(SC_PATH)
    if a.ids != "all":
        want = set(a.ids.split(",")); scs = [s for s in scs if s["scaffold_id"] in want or f"r{s['round']}" in want]
    done = {(e["scaffold_id"], e["task_id"]) for e in load_jsonl(a.out)}
    jobs = [(s["scaffold_id"], s["parsed"], t) for s in scs for t in pool if (s["scaffold_id"], t["task_id"]) not in done]
    random.Random(0).shuffle(jobs)  # interleave scaffolds so partial runs are balanced
    print(f"[{time.strftime('%H:%M:%S')}] evaluating {len(jobs)} episodes for {len(scs)} scaffolds", flush=True)
    run_episodes(E, jobs, a.out, concurrency=a.concurrency, demo_bank=bank, log_every=a.log_every)
    print(f"[{time.strftime('%H:%M:%S')}] finished", flush=True)

def cmd_pilot(a):
    import mlx.core as mx
    from mlx_lm import generate
    E = get_engine(a)
    info = mx.metal.device_info() if hasattr(mx, "metal") else {}
    print("device", mx.default_device(), {k: info.get(k) for k in ("device_name", "memory_size", "architecture")})
    prompt = E.encode(S.meta_prefix(S.META_PROMPT, E.assistant_prefix))
    t = time.time(); x = E.model(mx.array([prompt * 4])); mx.eval(x); pp = len(prompt) * 4 / (time.time() - t)
    t = time.time(); out = E.sample(prompt, n=1, temp=0.0, max_tokens=256); dt = time.time() - t
    single = len(out[0][0]) / dt
    t = time.time(); outs = E.sample(prompt, n=16, temp=1.0, max_tokens=256); dt = time.time() - t
    batched = sum(len(o[0]) for o in outs) / dt
    res = dict(model=a.model, prefill_tok_s=pp, single_stream_tok_s=single, batch16_tok_s=batched)
    print(json.dumps(res)); json.dump(res, open(f"{DATA}/throughput_{os.path.basename(a.model)}.json", "w"))
    if a.max_tasks:
        from engine import run_episodes
        pool = json.load(open(f"{DATA}/task_pool.json")); rng = random.Random(5); rng.shuffle(pool)
        bank = json.load(open(f"{DATA}/demo_bank.json"))
        sc = S.parse_scaffold(HUMAN_REACT)
        t = time.time()
        run_episodes(E, [("pilot_human", sc, tk) for tk in pool[: a.max_tasks]], f"{DATA}/pilot_{os.path.basename(a.model)}.jsonl",
                     concurrency=a.concurrency, demo_bank=bank, log_every=8)
        print("pilot wall", time.time() - t)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd"); p.add_argument("--model", default="models/Qwen2.5-7B-Instruct-4bit")
    p.add_argument("--round", type=int, default=1); p.add_argument("--n", type=int, default=8)
    p.add_argument("--ids", default="all"); p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max_tokens", type=int, default=160); p.add_argument("--max_tasks", type=int, default=0)
    p.add_argument("--log_every", type=int, default=25); p.add_argument("--out", default=EP_PATH)
    a = p.parse_args()
    dict(splits=cmd_splits, propose=cmd_propose, evaluate=cmd_evaluate, pilot=cmd_pilot)[a.cmd](a)
