"""v4 driver: certifiable scaffold search with 7B/14B/32B open coding agents on fresh LiveCodeBench problems.
Run from coding_v4_fresh/ with the GPU environment:
    python harness/runner4.py pilot                 # plumbing + timing on 20 non-pool problems (tasks_v4_pilot.json)
    python harness/runner4.py price-struct          # outcome-blind LM prices of the 16 structured configurations
    python harness/runner4.py run [RUN ...]         # the pre-registered runs (default: all 9, in pre-registered order)
Environment: CAP_MODELS (dir of HF model folders), CAP_TESTS (hidden tests), CAP_PY (python for vLLM / scorer, default
this interpreter), PY_EVAL (python for the sandboxed evaluator), CAP_WORKERS (evaluation threads).

Backend (GPU_RUNS.md option B): one vLLM OpenAI-compatible server at a time on the job's GPU, started and stopped by
`Server` as the requested model changes; requests carry a per-request seed derived from the request key (as the v3
llama.cpp engine did), top-k 100. Request keys and the cache record format are those of v3 (runner.py), so runs resume
from cache/llm_cache.jsonl and evaluations from cache/eval_*.jsonl.
"""
import hashlib, json, os, pickle, signal, socket, subprocess, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agent as A
import agent4 as G

ROOT = os.getcwd()
CACHE = os.environ.get("CAP_CACHE", "cache")       # the pilot uses a separate cache (cache_pilot/) and log
LLM_CACHE = f"{CACHE}/llm_cache.jsonl"; EVAL_HID = f"{CACHE}/eval_hidden.jsonl"; EVAL_VIS = f"{CACHE}/eval_visible.jsonl"
LOG = os.environ.get("CAP_LOG", "logs/run_v4.log")
CAP_PY = os.environ.get("CAP_PY", sys.executable)
PY_EVAL = os.environ.get("PY_EVAL", sys.executable)
WORKERS = int(os.environ.get("CAP_WORKERS", "12"))
MODELS_DIR = os.environ.get("CAP_MODELS", "models")
TEMP_AGENT = 0.8; TEMP_PROPOSER = 1.0; MAX_TOK = 1024; ST_MAX_TOK = 512; TOP_K = 100; PROP_MAX_TOK = 600
MAX_MODEL_LEN = 16384
N_PER_ROUND = 2
N_CM = 5                     # default samples per task for the compute-matched control (x0 + 4)
PROPOSER = "vllm:Qwen2.5-32B-Instruct"
PRIOR = "Qwen2.5-7B-Instruct"; PRIOR_ROBUST = "Qwen2.5-32B-Instruct"
AGENTS = {"7B": "vllm:Qwen2.5-Coder-7B-Instruct", "14B": "vllm:Qwen2.5-Coder-14B-Instruct",
          "32B": "vllm:Qwen2.5-Coder-32B-Instruct"}
RUN_ORDER = [(m, s) for s in (0, 1, 2) for m in ("7B", "14B", "32B")]

for d in (CACHE, "logs", "data", "results", ".tmp"): os.makedirs(d, exist_ok=True)


def log(*a):
    s = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    with open(LOG, "a") as f: f.write(s + "\n")
    print(s, flush=True)


def _load_jsonl(p, key="key"):
    d = {}
    if os.path.exists(p):
        for l in open(p):
            try:
                r = json.loads(l); d[r[key]] = r
            except Exception:
                pass
    return d


def load_tasks():
    T = []
    for p in os.environ.get("CAP_TASKS", "data/tasks_v4.json").split(":"):
        if os.path.exists(p): T += json.load(open(p))
    return T


TASKS = load_tasks(); TBY = {t["task_id"]: t for t in TASKS}
_LC = _load_jsonl(LLM_CACHE); _EH = _load_jsonl(EVAL_HID); _EV = _load_jsonl(EVAL_VIS)
_lock = threading.Lock()
CALLS = {"sent": 0, "errors": 0, "overflow": 0}


def req_key(model, messages, temperature, max_tokens, tag):   # identical to v3 runner.py
    return hashlib.sha256(json.dumps([model, messages, temperature, max_tokens, tag], sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ vLLM server management
class Server:
    proc = None; name = None; port = None

    @classmethod
    def ensure(cls, name):
        if cls.name == name and cls.proc and cls.proc.poll() is None: return
        cls.stop()
        path = os.path.join(MODELS_DIR, name)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); cls.port = s.getsockname()[1]
        big = "32B" in name
        args = [CAP_PY, "-m", "vllm.entrypoints.openai.api_server", "--model", path, "--served-model-name", name,
                "--dtype", "bfloat16", "--max-model-len", str(MAX_MODEL_LEN), "--gpu-memory-utilization", "0.92",
                "--enable-prefix-caching", "--port", str(cls.port), "--host", "127.0.0.1", "--seed", "0",
                "--max-num-seqs", "128" if big else "256", "--generation-config", "vllm"]
        lf = open(f"logs/vllm_{name}.log", "a")
        t0 = time.time()
        cls.proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        cls.name = name
        while True:
            if cls.proc.poll() is not None: raise RuntimeError(f"vLLM server for {name} exited; see logs/vllm_{name}.log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/health", timeout=5) as r:
                    if r.status == 200: break
            except Exception:
                pass
            if time.time() - t0 > 3600: raise RuntimeError("vLLM server did not start within 1 h")
            time.sleep(5)
        log(f"server up: {name} in {time.time() - t0:.0f}s (port {cls.port})")

    @classmethod
    def stop(cls):
        if cls.proc and cls.proc.poll() is None:
            os.killpg(cls.proc.pid, signal.SIGTERM)
            try:
                cls.proc.wait(120)
            except subprocess.TimeoutExpired:
                os.killpg(cls.proc.pid, signal.SIGKILL); cls.proc.wait(60)
            log(f"server stopped: {cls.name}")
        cls.proc = None; cls.name = None
        time.sleep(3)


def _post(body, timeout=1800):
    url = f"http://127.0.0.1:{Server.port}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _one(k, r):
    name = r["model"].split(":", 1)[1]
    body = {"model": name, "messages": r["messages"], "temperature": r["temperature"], "max_tokens": r["max_tokens"],
            "top_k": TOP_K, "seed": int(k[:8], 16), "n": 1}
    for attempt in range(5):
        try:
            d = _post(body)
            c = d["choices"][0]; u = d.get("usage") or {}
            return {"key": k, "model": r["model"], "tag": r["tag"], "text": c["message"]["content"] or "",
                    "stop_reason": {"stop": "end_turn", "length": "max_tokens"}.get(c.get("finish_reason"), c.get("finish_reason")),
                    "in_tok": u.get("prompt_tokens", 0), "out_tok": u.get("completion_tokens", 0), "t": time.time()}
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:400]
            if e.code == 400 and ("context length" in msg or "maximum" in msg or "too long" in msg):
                CALLS["overflow"] += 1
                return {"key": k, "model": r["model"], "tag": r["tag"], "text": "", "stop_reason": "context_overflow",
                        "in_tok": 0, "out_tok": 0, "t": time.time()}
            err = f"HTTP {e.code}: {msg}"
        except Exception as e:
            err = repr(e)[:300]
        CALLS["errors"] += 1
        time.sleep(5 * (attempt + 1))
    log("REQUEST FAILED", k[:12], err)
    return None


def llm_batch(reqs, conc=None):
    """reqs: list of dict(model 'vllm:<name>', messages, temperature, max_tokens, tag). Returns cache records."""
    keys = [req_key(r["model"], r["messages"], r["temperature"], r["max_tokens"], r["tag"]) for r in reqs]
    bym = {}
    for k, r in zip(keys, reqs):
        if k not in _LC: bym.setdefault(r["model"], {})[k] = r
    for m, d in bym.items():
        Server.ensure(m.split(":", 1)[1])
        t0 = time.time(); items = list(d.items())
        c = conc or (128 if "32B" in m else 256)
        with ThreadPoolExecutor(c) as ex, open(LLM_CACHE, "a") as f:
            for rec in ex.map(lambda kr: _one(*kr), items):
                if rec is None: continue
                with _lock:
                    _LC[rec["key"]] = rec; f.write(json.dumps(rec) + "\n")
        CALLS["sent"] += len(items)
        toks = sum(_LC[k]["out_tok"] for k, _ in items if k in _LC)
        log(f"llm {m} n={len(items)} {time.time() - t0:.0f}s out_tok={toks} total_sent={CALLS['sent']} "
            f"errors={CALLS['errors']} overflow={CALLS['overflow']}")
    return [_LC.get(k) for k in keys]


# ------------------------------------------------------------------ evaluation (CPU, sandboxed subprocess)
def _run_eval(cmd, jobs, cache, path):
    jobs = [j for j in jobs if j["key"] not in cache]
    seen = set(); jj = []
    for j in jobs:
        if j["key"] not in seen: seen.add(j["key"]); jj.append(j)
    if not jj: return
    tag = hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
    inp = f".tmp/eval_{cmd}_{tag}.jsonl"; outp = inp.replace(".jsonl", "_out.jsonl")
    with open(inp, "w") as f:
        for j in jj: f.write(json.dumps(j) + "\n")
    t0 = time.time()
    p = subprocess.run([PY_EVAL, os.path.join(HERE, "evaluator4.py"), cmd, inp, outp, "--workers", str(WORKERS)],
                       capture_output=True, text=True)
    if p.returncode != 0 or not os.path.exists(outp):
        log("EVAL FAILED", cmd, p.stderr[-800:]); raise RuntimeError(p.stderr[-800:])
    with _lock, open(path, "a") as f:
        for l in open(outp):
            r = json.loads(l); cache[r["key"]] = r; f.write(json.dumps(r) + "\n")
    os.remove(inp); os.remove(outp)
    log(f"eval {cmd} n={len(jj)} {time.time() - t0:.0f}s")


def _tests_hash(tests):
    return hashlib.sha256(json.dumps(tests, sort_keys=True).encode()).hexdigest()[:12]


def eval_tests(items):
    """items: list of (task_id, program, tests). Returns dict key -> record. Key includes the test-set hash."""
    jobs = [{"key": A.code_key(t + "|" + _tests_hash(ts), p), "task_id": t, "code": p, "tests": ts} for t, p, ts in items]
    _run_eval("visible", jobs, _EV, EVAL_VIS)
    return {j["key"]: _EV[j["key"]] for j in jobs}


def vis_key(t, p):
    return A.code_key(t + "|" + _tests_hash(G.visible_tests(TBY[t])), p)


def eval_hidden(items):
    jobs = [{"key": A.code_key(t, p), "task_id": t, "code": p} for t, p in items]
    _run_eval("hidden", jobs, _EH, EVAL_HID)
    return {j["key"]: _EH[j["key"]] for j in jobs}


def attach_hidden(rows):
    res = eval_hidden([(r["task_id"], r["program"]) for r in rows])
    for r in rows:
        e = res[r["program_key"]]; r["passed"] = int(e["passed"]); r["hidden_status"] = e["status"]
    return rows


def _req(model, messages, tag, max_tokens=MAX_TOK, temperature=TEMP_AGENT):
    return {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "tag": tag}


def _prog(t, rec):
    return G.final_program(TBY[t], A.extract_code(rec["text"] if rec else ""))


# ------------------------------------------------------------------ structured tree (all 16 configurations)
CHAINS = ("repair_vis", "repair_self", "resample")


def structured_tree(model, seed, tids, phase):
    p = f"{CACHE}/tree_{model.split(':')[-1]}_seed{seed}_{phase}.pkl"
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    tg = f"v4|seed{seed}"
    log(f"[{model} s{seed} {phase}] round 0: x0 + self-tests for {len(tids)} tasks")
    reqs = [_req(model, [{"role": "user", "content": G.default_message(TBY[t])}], f"{tg}|x0") for t in tids]
    reqs += [_req(model, [{"role": "user", "content": G.selftest_message(TBY[t])}], f"{tg}|selftest", ST_MAX_TOK) for t in tids]
    recs = llm_batch(reqs); n = len(tids)
    tree = {}
    for i, t in enumerate(tids):
        x0, st = recs[i], recs[n + i]
        tree[t] = {"selftests": G.parse_selftests(st["text"] if st else "", TBY[t]), "selftest_key": st["key"] if st else None,
                   "chains": {}}
        a0 = {"program": _prog(t, x0), "text": x0["text"] if x0 else "", "rec_key": x0["key"] if x0 else None}
        for c in CHAINS: tree[t]["chains"][c] = [dict(a0)]
    _evaluate_new(tree, [(t, c, 0) for t in tids for c in CHAINS])
    for k in (1, 2, 3):
        active = []
        for t in tids:
            for c in CHAINS:
                at = tree[t]["chains"][c]
                if len(at) != k: continue
                if not G.accepted(at[-1]["vis"], at[-1]["self"], c != "repair_vis"): active.append((t, c))
        if not active: break
        reqs = []
        for t, c in active:
            at = tree[t]["chains"][c]
            if c == "resample":
                reqs.append(_req(model, [{"role": "user", "content": G.default_message(TBY[t])}], f"{tg}|resample|a{k}"))
            else:
                msgs = [{"role": "user", "content": G.default_message(TBY[t])}]
                for a in at:
                    msgs.append({"role": "assistant", "content": a["text"]})
                    msgs.append({"role": "user", "content": G.repair_message(a["vis"]["results"],
                                                                             a["self"]["results"] if c == "repair_self" else None)})
                reqs.append(_req(model, msgs, f"{tg}|{c}|a{k}"))
        log(f"[{model} s{seed} {phase}] round {k}: {len(reqs)} requests")
        recs = llm_batch(reqs)
        for (t, c), r in zip(active, recs):
            tree[t]["chains"][c].append({"program": _prog(t, r), "text": r["text"] if r else "", "rec_key": r["key"] if r else None})
        _evaluate_new(tree, [(t, c, k) for t, c in active])
    pickle.dump(tree, open(p, "wb"))
    return tree


def _evaluate_new(tree, idx):
    items_v = [(t, tree[t]["chains"][c][k]["program"], G.visible_tests(TBY[t])) for t, c, k in idx]
    items_s = [(t, tree[t]["chains"][c][k]["program"], G.visible_tests(TBY[t]) + tree[t]["selftests"]) for t, c, k in idx]
    ev = eval_tests(items_v + items_s)
    for t, c, k in idx:
        a = tree[t]["chains"][c][k]
        vt = G.visible_tests(TBY[t])
        a["vis"] = ev[A.code_key(t + "|" + _tests_hash(vt), a["program"])]
        full = ev[A.code_key(t + "|" + _tests_hash(vt + tree[t]["selftests"]), a["program"])]
        res = full["results"]
        sres = res if (len(res) == 1 and res[0]["test"] in ("<module>", "<all>", "<harness>")) else res[len(vt):]
        a["self"] = {"results": sres, "all_ok": bool(full["all_ok"])}


def tree_episodes(model, seed, tree, phase):
    rows = []
    for t, d in tree.items():
        for cfg in G.configs():
            use_self = cfg["tests"] == "self"
            ch = "resample" if cfg["mode"] == "resample" else ("repair_self" if use_self else "repair_vis")
            at = d["chains"][ch]
            used = 0
            for j in range(cfg["rounds"] + 1):
                used = j
                if G.accepted(at[j]["vis"], at[j]["self"], use_self) or j == len(at) - 1: break
            assert used <= cfg["rounds"]
            best = max(range(used + 1), key=lambda j: (G.score(at[j]["vis"], at[j]["self"], use_self), -j))
            prog = at[best]["program"]
            ncalls = used + 1 + (1 if (use_self and cfg["rounds"] > 0) else 0)
            toks = [_LC[a["rec_key"]] for a in at[:used + 1] if a["rec_key"] in _LC]
            if use_self and cfg["rounds"] > 0 and d["selftest_key"] in _LC: toks.append(_LC[d["selftest_key"]])
            rows.append({"model": model, "seed": seed, "task_id": t, "phase": phase, "arm": "structured", "hid": cfg["cid"],
                         "mode": cfg["mode"], "tests": cfg["tests"], "rounds": cfg["rounds"], "program": prog,
                         "program_key": A.code_key(t, prog), "attempts_used": used + 1, "chosen_attempt": best,
                         "n_calls": ncalls, "n_selftests": len(d["selftests"]), "vis_ok_x0": bool(at[0]["vis"]["all_ok"]),
                         "vis_ok": bool(at[best]["vis"]["all_ok"]), "in_tok": sum(r["in_tok"] for r in toks),
                         "out_tok": sum(r["out_tok"] for r in toks)})
    return rows


# ------------------------------------------------------------------ compute-matched control (pre-registered)
def cm_episodes(model, seed, tree, tids, phase):
    """N_CM default samples per task: x0 (shared with the tree) + 4 independent draws (tags cm|a1..a4). For k = 1..N_CM
    the system cm_k returns the MBR-exec choice among the first k samples (public-test inputs only). Each sample's own
    hidden outcome is stored for the exploratory pass@k reference."""
    tg = f"v4|seed{seed}"
    reqs = [_req(model, [{"role": "user", "content": G.default_message(TBY[t])}], f"{tg}|cm|a{j}") for t in tids for j in range(1, N_CM)]
    log(f"[{model} s{seed} {phase}] compute-matched samples: {len(reqs)} requests")
    recs = llm_batch(reqs)
    samp = {}
    for i, t in enumerate(tids):
        x0 = tree[t]["chains"]["resample"][0]
        s = [(x0["program"], x0["rec_key"])]
        for j in range(1, N_CM):
            r = recs[i * (N_CM - 1) + j - 1]
            s.append((_prog(t, r), r["key"] if r else None))
        samp[t] = s
    vis = eval_tests([(t, p, G.visible_tests(TBY[t])) for t in tids for p, _ in samp[t]])
    hid = eval_hidden([(t, p) for t in tids for p, _ in samp[t]])
    rows = []
    for t in tids:
        S = samp[t]
        vrec = [vis[A.code_key(t + "|" + _tests_hash(G.visible_tests(TBY[t])), p)] for p, _ in S]
        hp = [int(hid[A.code_key(t, p)]["passed"]) for p, _ in S]
        for k in range(1, N_CM + 1):
            j = G.mbr_exec([(S[i][0], vrec[i]) for i in range(k)])
            toks = [_LC[rk] for _, rk in S[:k] if rk in _LC]
            rows.append({"model": model, "seed": seed, "task_id": t, "phase": phase, "arm": "cm", "hid": f"cm_k{k}",
                         "program": S[j][0], "program_key": A.code_key(t, S[j][0]), "attempts_used": k,
                         "chosen_attempt": j, "n_calls": k, "passed": hp[j], "sample_passed": hp[:k],
                         "in_tok": sum(r["in_tok"] for r in toks), "out_tok": sum(r["out_tok"] for r in toks)})
    return rows


# ------------------------------------------------------------------ free text (open-weight proposer)
def propose(run, rnd, meta, n, start_idx):
    got = []; tries = 0
    while len(got) < n and tries < 4 * n:
        reqs = [{"model": PROPOSER, "messages": [{"role": "user", "content": meta}], "temperature": TEMP_PROPOSER,
                 "max_tokens": PROP_MAX_TOK, "tag": f"v4|{run}|propose|round{rnd}|try{tries + i}"} for i in range(n - len(got))]
        tries += len(reqs)
        for rec in llm_batch(reqs):
            t = A.clean_proposal(rec["text"] if rec else "")
            if A.valid_proposal(t) and t not in [g["text"] for g in got] and t != G.DEFAULT_INSTRUCTION:
                got.append({"hid": f"f{start_idx + len(got):02d}_r{rnd}", "text": t, "round": rnd, "run": run,
                            "proposer": PROPOSER, "proposal_key": rec["key"]})
    return got


def freetext_episodes(model, seed, scaffolds, tids, phase):
    reqs, idx = [], []
    for sc in scaffolds:
        for t in tids:
            reqs.append(_req(model, [{"role": "user", "content": G.first_message(TBY[t], sc["text"])}], f"v4|seed{seed}|free|{sc['hid']}"))
            idx.append((sc["hid"], t))
    recs = llm_batch(reqs)
    rows = []
    for (hid, t), rec in zip(idx, recs):
        prog = _prog(t, rec)
        rows.append({"model": model, "seed": seed, "task_id": t, "phase": phase, "arm": "freetext", "hid": hid,
                     "program": prog, "program_key": A.code_key(t, prog), "attempts_used": 1, "n_calls": 1,
                     "in_tok": rec["in_tok"] if rec else 0, "out_tok": rec["out_tok"] if rec else 0})
    return rows


# ------------------------------------------------------------------ LM prior (teacher forcing on the GPU)
def price_texts(items, model=PRIOR, condition="meta", out="data/lm_bits_v4.jsonl"):
    """items: list of {id, text}. b = -log2 p(text + <|im_end|> | META_PROMPT[, menu]) under `model` (bf16)."""
    ctx = G.META_PROMPT if condition == "meta" else G.META_PROMPT + "\n\n" + G.MENU_DESCRIBED
    done = {}
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done[(r["id"], r["condition"], r["model"])] = r["bits"]
    todo = [i for i in items if (i["id"], condition, model) not in done]
    if todo:
        Server.stop()
        inp = f".tmp/price_{hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]}.jsonl"
        with open(inp, "w") as f:
            for i in todo: f.write(json.dumps({"id": i["id"], "condition": condition, "context": ctx, "text": i["text"]}) + "\n")
        scorer = os.path.join(os.path.dirname(ROOT), "lm_prior_menu", "harness", "lm_score.py")
        p = subprocess.run([CAP_PY, scorer, os.path.join(MODELS_DIR, model), inp, out, "--label", model],
                           capture_output=True, text=True)
        if p.returncode != 0: log("PRICE FAILED", p.stderr[-800:]); raise RuntimeError(p.stderr[-800:])
        log(f"priced {len(todo)} texts under {model} ({condition})")
        for l in open(out):
            r = json.loads(l); done[(r["id"], r["condition"], r["model"])] = r["bits"]
    return {i["id"]: done[(i["id"], condition, model)] for i in items}


def struct_items():
    return [{"id": f"struct|{c['cid']}", "text": G.config_as_text(c)} for c in G.configs()]


def price_struct():
    for m, c in ((PRIOR, "meta"), (PRIOR_ROBUST, "meta"), (PRIOR, "menu")):
        b = price_texts(struct_items(), m, c)
        log(f"structured prices {m} {c}: " + ", ".join(f"{k.split('|')[1]}={v:.1f}" for k, v in b.items()))


# ------------------------------------------------------------------ one model-seed run
def passrate(rows, hid, split_label):
    a = [r["passed"] for r in rows if r["hid"] == hid and TBY[r["task_id"]]["split"] == split_label]
    return sum(a) / max(len(a), 1)


def write_rows(rows, path):
    with open(path, "w") as f:
        for r in rows:
            t = TBY[r["task_id"]]
            f.write(json.dumps(dict(r, platform=t["platform"], difficulty=t["difficulty"], kind=t["kind"],
                                    family_topic=t["family_topic"], family_fine=t["family_fine"], split=t["split"],
                                    split3=t["split3"])) + "\n")


def run_name(size, seed):
    return f"coder-{size.lower()}_s{seed}"


def run_one(size, seed, search_ids, fresh_ids):
    model = AGENTS[size]; tagm = run_name(size, seed)
    done_p = f"data/episodes_v4_{tagm}.jsonl"
    if os.path.exists(done_p): log(f"run {tagm} already complete"); return
    t0 = time.time()
    # 1. structured search phase + compute-matched samples (SEARCH)
    tree = structured_tree(model, seed, search_ids, "search")
    srows = attach_hidden(tree_episodes(model, seed, tree, "search"))
    cmrows = cm_episodes(model, seed, tree, search_ids, "search")
    log(f"[{tagm}] structured + compute-matched search done {time.time() - t0:.0f}s")
    # 2. free text: round 1 (outcome-blind meta-prompt), round 2 (split-A pass rates of this run)
    scp = f"data/freetext_scaffolds_v4_{tagm}.jsonl"
    scaff = [json.loads(l) for l in open(scp)] if os.path.exists(scp) else []
    if not any(s["round"] == 1 for s in scaff):
        scaff = propose(tagm, 1, G.META_PROMPT, N_PER_ROUND, 0)
        with open(scp, "w") as f:
            for s in scaff: f.write(json.dumps(s) + "\n")
    r1 = attach_hidden(freetext_episodes(model, seed, [s for s in scaff if s["round"] == 1], search_ids, "search"))
    if not any(s["round"] == 2 for s in scaff):
        hist = [(G.DEFAULT_INSTRUCTION, passrate(srows, G.DEFAULT_CID, "A"))] + [(s["text"], passrate(r1, s["hid"], "A")) for s in scaff]
        meta2 = G.feedback_meta_prompt(hist)
        new = propose(tagm, 2, meta2, N_PER_ROUND, N_PER_ROUND)
        for s in new: s["feedback_prompt_sha"] = hashlib.sha256(meta2.encode()).hexdigest()[:12]
        scaff += new
        with open(scp, "w") as f:
            for s in scaff: f.write(json.dumps(s) + "\n")
    r2 = attach_hidden(freetext_episodes(model, seed, [s for s in scaff if s["round"] == 2], search_ids, "search"))
    log(f"[{tagm}] free text search done {time.time() - t0:.0f}s")
    # 3. LM-prior prices of the proposals (primary 7B; robustness 32B; exploratory menu-conditioned 7B)
    items = [{"id": f"{tagm}|{s['hid']}", "text": s["text"]} for s in scaff]
    price_texts(items); price_texts(items, PRIOR_ROBUST); price_texts(items, PRIOR, "menu")
    # 4. selection on SEARCH only (pre-registered rules), frozen to disk BEFORE the fresh phase
    import certify4 as C4
    sel = C4.select_run(srows + r1 + r2, scaff, tagm)
    with open("results/selections_v4.jsonl", "a") as f:
        f.write(json.dumps(dict(sel, run=tagm, model=model, seed=seed, frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    log(f"[{tagm}] selections frozen: arm2={sel['arm2_struct_ca']} fresh_freetext={sel['fresh_freetext']}")
    # 5. fresh (sealed) phase: full structured tree, compute-matched samples, selected free-text scaffolds
    ftree = structured_tree(model, seed, fresh_ids, "fresh")
    frows = attach_hidden(tree_episodes(model, seed, ftree, "fresh"))
    fcm = cm_episodes(model, seed, ftree, fresh_ids, "fresh")
    fsc = [s for s in scaff if s["hid"] in sel["fresh_freetext"]]
    ffree = attach_hidden(freetext_episodes(model, seed, fsc, fresh_ids, "fresh"))
    allr = srows + cmrows + r1 + r2 + frows + fcm + ffree
    write_rows(allr, done_p)
    log(f"[{tagm}] RUN COMPLETE {time.time() - t0:.0f}s rows={len(allr)} calls={CALLS}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    try:
        if cmd == "pilot":
            ids = [t["task_id"] for t in TASKS if t["split3"] == "PILOT"]
            args = sys.argv[2:] or ["7B"]
            sizes = [a for a in args if a in AGENTS]
            for size in sizes:
                t0 = time.time(); model = AGENTS[size]
                tree = structured_tree(model, 99, ids, "pilot")
                rows = attach_hidden(tree_episodes(model, 99, tree, "pilot"))
                cm = cm_episodes(model, 99, tree, ids, "pilot")
                n0 = sum(r["passed"] for r in rows if r["hid"] == G.DEFAULT_CID)
                log(f"PILOT {size}: {len(ids)} tasks, {time.time() - t0:.0f}s, default passes {n0}, calls={CALLS}")
            if "propose" in args:
                sc = propose("pilot", 1, G.META_PROMPT, 2, 0)
                log("PILOT proposals: " + json.dumps([s["text"][:200] for s in sc]))
            Server.stop()
        elif cmd == "price-struct":
            price_struct()
        elif cmd == "run":
            search = sorted(t["task_id"] for t in TASKS if t["split3"] == "SEARCH")
            fresh = sorted(t["task_id"] for t in TASKS if t["split3"] == "FRESH")
            todo = sys.argv[2:]
            for size, seed in RUN_ORDER:
                if todo and run_name(size, seed) not in todo: continue
                run_one(size, seed, search, fresh)
        Server.stop()
    except BaseException as e:
        import traceback
        log("FAILED", repr(e), traceback.format_exc()[-2000:])
        Server.stop()
        raise


if __name__ == "__main__":
    main()
