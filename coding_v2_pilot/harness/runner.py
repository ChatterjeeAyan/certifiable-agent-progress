"""Experiment driver. Runs INSIDE the analysis kernel (needs the `host` object for hosted-model calls).
   exec(open('harness/runner.py').read()); then call stage functions (see run_all()).
Every hosted-model call is cached in cache/llm_cache.jsonl keyed by sha256 of (model, messages, temperature,
max_tokens, replicate tag); evaluation results are cached by program hash in cache/eval_*.jsonl.
"""
import json, os, sys, time, hashlib, subprocess, threading, random
sys.path.insert(0, "harness")
import agent as A

ROOT = os.getcwd()
LLM_CACHE = "cache/llm_cache.jsonl"; EVAL_PLUS = "cache/eval_plus.jsonl"; EVAL_VIS = "cache/eval_visible.jsonl"
LOG = "logs/run.log"
# evaluator always runs under the conda 'python' env interpreter (has numpy/psutil); the driver kernel may differ
PY_EVAL = __import__("os").environ.get("PY_EVAL", __import__("sys").executable)  # was a machine-specific absolute path in the frozen copy
TEMP_AGENT = 0.8; TEMP_PROPOSER = 1.0; MAX_TOK = 3000
TASKS = json.load(open("data/tasks.json")); TBY = {t["task_id"]: t for t in TASKS}

def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    with open(LOG, "a") as f: f.write(s + "\n")

def _load_jsonl(p, key="key"):
    d = {}
    if os.path.exists(p):
        for l in open(p):
            try: r = json.loads(l); d[r[key]] = r
            except Exception: pass
    return d

_LC = _load_jsonl(LLM_CACHE); _EP = _load_jsonl(EVAL_PLUS); _EV = _load_jsonl(EVAL_VIS)
_lock = threading.Lock()
CALLS = {"sent": 0, "errors": 0}

def req_key(model, messages, temperature, max_tokens, tag):
    return hashlib.sha256(json.dumps([model, messages, temperature, max_tokens, tag], sort_keys=True).encode()).hexdigest()

# ---- local open-weight backend (used when hosted calls are capped): model ids "local:<gguf filename>"
LOCAL_PY = os.environ.get("LOCAL_PY", os.path.join(ROOT, "venv_lcp", "bin", "python"))  # llama-cpp-python 0.3.38 rebuilt CPU-only (GGML_METAL=OFF)
LOCAL_MAX_TOK = 1024

def _local_batch(model, items):
    gguf = os.path.join("gguf", model.split(":", 1)[1])
    tag = hashlib.sha256((model + str(time.time())).encode()).hexdigest()[:8]
    inp = f".tmp/local_{tag}.jsonl"; outp = f".tmp/local_{tag}_out.jsonl"; os.makedirs(".tmp", exist_ok=True)
    with open(inp, "w") as f:
        for k, r in items:
            f.write(json.dumps({"key": k, "messages": r["messages"], "temperature": r["temperature"], "max_tokens": min(r["max_tokens"], LOCAL_MAX_TOK)}) + "\n")
    t0 = time.time()
    p = subprocess.run([LOCAL_PY, "harness/local_engine.py", gguf, inp, outp, "--n_seq", "32", "--threads", "16"], capture_output=True, text=True)
    if p.returncode != 0: log("LOCAL ENGINE FAILED", p.stderr[-800:]); raise RuntimeError(p.stderr[-800:])
    meta = {k: r for k, r in items}
    with open(LLM_CACHE, "a") as f:
        for l in open(outp):
            o = json.loads(l); r = meta[o["key"]]
            rec = {"key": o["key"], "model": model, "tag": r["tag"], "text": o["text"], "stop_reason": o["stop_reason"],
                   "in_tok": o["in_tok"], "out_tok": o["out_tok"], "t": time.time()}
            _LC[o["key"]] = rec; f.write(json.dumps(rec) + "\n")
    CALLS["sent"] += len(items)
    log(f"local {model} n={len(items)} {time.time()-t0:.0f}s total_sent={CALLS['sent']}")

def llm_batch(reqs, chunk=512, conc=32, max_retry=4):
    loc = [r for r in reqs if r["model"].startswith("local:")]
    if loc:
        keys = [req_key(r["model"], r["messages"], r["temperature"], r["max_tokens"], r["tag"]) for r in reqs]
        bym = {}
        for k, r in zip(keys, reqs):
            if r["model"].startswith("local:") and k not in _LC: bym.setdefault(r["model"], {})[k] = r
        for m, d in bym.items(): _local_batch(m, list(d.items()))
        hosted = [r for r in reqs if not r["model"].startswith("local:")]
        if hosted: _hosted_batch(hosted, chunk, conc, max_retry)
        return [_LC.get(k) for k in keys]
    return _hosted_batch(reqs, chunk, conc, max_retry)

def _hosted_batch(reqs, chunk=512, conc=32, max_retry=4):
    """reqs: list of dict(model, messages, temperature, max_tokens, tag). Returns list of cache records."""
    keys = [req_key(r["model"], r["messages"], r["temperature"], r["max_tokens"], r["tag"]) for r in reqs]
    todo = [(k, r) for k, r in zip(keys, reqs) if k not in _LC]
    seen = set(); uniq = []
    for k, r in todo:
        if k not in seen: seen.add(k); uniq.append((k, r))
    for attempt in range(max_retry):
        if not uniq: break
        failed = []
        for i in range(0, len(uniq), chunk):
            part = uniq[i:i + chunk]
            payload = [{"messages": r["messages"], "model": r["model"], "max_tokens": r["max_tokens"],
                        "temperature": r["temperature"], "thinking": {"type": "disabled"}} for _, r in part]
            t0 = time.time()
            out = host.llm(payload, max_concurrency=conc)
            CALLS["sent"] += len(part)
            with open(LLM_CACHE, "a") as f:
                for (k, r), o in zip(part, out):
                    if "error" in o:
                        failed.append((k, r)); CALLS["errors"] += 1; continue
                    u = o.get("usage") or {}
                    rec = {"key": k, "model": r["model"], "tag": r["tag"], "text": o.get("text", ""), "stop_reason": o.get("stop_reason"),
                           "in_tok": (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0),
                           "out_tok": u.get("output_tokens") or 0, "t": time.time()}
                    _LC[k] = rec; f.write(json.dumps(rec) + "\n")
            errs = [o["error"][:160] for o in out if "error" in o]
            log(f"llm chunk {i//chunk} n={len(part)} {time.time()-t0:.0f}s errors={len(errs)} total_sent={CALLS['sent']}", errs[:2])
        uniq = failed
        if failed: time.sleep(20 * (attempt + 1))
    return [_LC.get(k) for k in keys]

def _run_eval(cmd, jobs, cache, path, workers=14):
    jobs = [j for j in jobs if j["key"] not in cache]
    seen = set(); jj = []
    for j in jobs:
        if j["key"] not in seen: seen.add(j["key"]); jj.append(j)
    if not jj: return
    tag = hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
    inp = f".tmp/eval_{cmd}_{tag}.jsonl"; outp = inp.replace(".jsonl", "_out.jsonl")
    os.makedirs(".tmp", exist_ok=True)
    with open(inp, "w") as f:
        for j in jj: f.write(json.dumps(j) + "\n")
    t0 = time.time()
    p = subprocess.run([PY_EVAL, "harness/evaluator.py", cmd, inp, outp, "--workers", str(workers)], capture_output=True, text=True)
    if p.returncode != 0 or not os.path.exists(outp):
        log("EVAL FAILED", cmd, p.stderr[-800:]); raise RuntimeError(p.stderr[-800:])
    with _lock, open(path, "a") as f:
        for l in open(outp):
            r = json.loads(l); cache[r["key"]] = r; f.write(json.dumps(r) + "\n")
    log(f"eval {cmd} n={len(jj)} {time.time()-t0:.0f}s")

def eval_visible(items):
    """items: list of (task_id, program). Returns dict key->record."""
    jobs = [{"key": A.code_key(t, p), "code": p, "tests": TBY[t]["visible_tests"], "entry_point": TBY[t]["entry_point"]} for t, p in items]
    _run_eval("visible", jobs, _EV, EVAL_VIS)
    return {j["key"]: _EV[j["key"]] for j in jobs}

def eval_plus(items, workers=14):
    jobs = [{"key": A.code_key(t, p), "task_id": t, "code": p} for t, p in items]
    _run_eval("plus", jobs, _EP, EVAL_PLUS, workers)
    return {j["key"]: _EP[j["key"]] for j in jobs}

# ------------------------------------------------------------------ structured arm
def structured_trajectories(models, seeds, task_ids=None):
    """Runs the 4 base trajectories (reason x shots) with up to 2 visible-test repair rounds.
    Returns dict[(model, seed, tid, r, e)] = list of steps [{program, vis_ok, rec}]"""
    task_ids = task_ids or [t["task_id"] for t in TASKS]
    traj = {}
    base = [(m, s, tid, r, e) for m in models for s in seeds for tid in task_ids for r in (0, 1) for e in (0, 2)]
    msgs = {b: [{"role": "user", "content": A.structured_first_message(TBY[b[2]], {"reason": b[3], "shots": b[4]})}] for b in base}
    for rnd in range(3):
        active = [b for b in base if (rnd == 0) or (b in traj and len(traj[b]) == rnd and not traj[b][-1]["vis_ok"])]
        if not active: break
        reqs = [{"model": b[0], "messages": msgs[b], "temperature": TEMP_AGENT, "max_tokens": MAX_TOK, "tag": f"seed{b[1]}|struct|r{b[3]}e{b[4]}|round{rnd}"} for b in active]
        log(f"structured round {rnd}: {len(reqs)} requests")
        recs = llm_batch(reqs)
        items = []
        for b, rec in zip(active, recs):
            prog = A.final_program(TBY[b[2]], A.extract_code(rec["text"] if rec else ""))
            traj.setdefault(b, []).append({"program": prog, "rec_key": rec["key"] if rec else None, "vis_ok": None})
            items.append((b[2], prog))
        vis = eval_visible(items)
        for b in active:
            st = traj[b][-1]; vr = vis[A.code_key(b[2], st["program"])]
            st["vis_ok"] = bool(vr["all_ok"])
            if not st["vis_ok"] and rnd < 2:
                msgs[b] = msgs[b] + [{"role": "assistant", "content": _LC[st["rec_key"]]["text"] if st["rec_key"] else ""},
                                     {"role": "user", "content": A.repair_message(vr["results"])}]
    return traj

def structured_episodes(traj):
    rows = []
    for (m, s, tid, r, e), steps in traj.items():
        for f in (0, 1, 2):
            j = 0
            while j < f and j < len(steps) - 1 and not steps[j]["vis_ok"]:
                j += 1
            st = steps[j]
            rows.append({"model": m, "seed": s, "task_id": tid, "arm": "structured", "hid": f"s_r{r}_e{e}_f{f}",
                         "program_key": A.code_key(tid, st["program"]), "program": st["program"], "n_calls": j + 1,
                         "repair_rounds_used": j, "vis_ok": st["vis_ok"],
                         "in_tok": sum(_LC[x["rec_key"]]["in_tok"] for x in steps[:j + 1] if x["rec_key"]),
                         "out_tok": sum(_LC[x["rec_key"]]["out_tok"] for x in steps[:j + 1] if x["rec_key"])})
    return rows

# ------------------------------------------------------------------ free-text arm
def propose(model, seed, rnd, meta, n, start_idx):
    """n valid, distinct proposals from `model` at temperature 1 given meta-prompt text."""
    got = []; tries = 0
    while len(got) < n and tries < 4 * n:
        reqs = [{"model": model, "messages": [{"role": "user", "content": meta}], "temperature": TEMP_PROPOSER,
                 "max_tokens": 600, "tag": f"seed{seed}|propose|round{rnd}|try{tries + i}"} for i in range(n - len(got))]
        tries += len(reqs)
        for rec in llm_batch(reqs):
            t = A.clean_proposal(rec["text"] if rec else "")
            if A.valid_proposal(t) and t not in [g["text"] for g in got] and t != A.DEFAULT_INSTRUCTION:
                got.append({"hid": f"f{start_idx + len(got):02d}_r{rnd}", "text": t, "round": rnd, "model": model, "seed": seed,
                            "proposal_key": rec["key"]})
    return got

def freetext_episodes(model, seed, scaffolds, task_ids=None):
    task_ids = task_ids or [t["task_id"] for t in TASKS]
    reqs, idx = [], []
    for sc in scaffolds:
        for tid in task_ids:
            reqs.append({"model": model, "messages": [{"role": "user", "content": A.first_message(TBY[tid], sc["text"])}],
                         "temperature": TEMP_AGENT, "max_tokens": MAX_TOK, "tag": f"seed{seed}|free|{sc['hid']}"})
            idx.append((sc["hid"], tid))
    recs = llm_batch(reqs)
    rows = []
    for (hid, tid), rec in zip(idx, recs):
        prog = A.final_program(TBY[tid], A.extract_code(rec["text"] if rec else ""))
        rows.append({"model": model, "seed": seed, "task_id": tid, "arm": "freetext", "hid": hid, "program_key": A.code_key(tid, prog),
                     "program": prog, "n_calls": 1, "repair_rounds_used": 0, "vis_ok": None,
                     "in_tok": rec["in_tok"] if rec else 0, "out_tok": rec["out_tok"] if rec else 0})
    return rows

def attach_plus(rows, workers=14):
    res = eval_plus([(r["task_id"], r["program"]) for r in rows], workers)
    for r in rows:
        e = res[r["program_key"]]; r["passed"] = int(e["passed"]); r["base_status"] = e["base"]; r["plus_status"] = e["plus"]
    return rows
