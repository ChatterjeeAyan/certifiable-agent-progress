"""v3 replication driver. Runs inside an analysis kernel that has the `host` object (hosted proposer calls only).
    os.chdir(<workspace>/v3); exec(open('harness/runner3.py').read()); run_v3(RUNS)
Builds on the v2 runner (llm_batch with the local llama.cpp backend, cached visible / plus evaluation).
All local generations, hosted proposals and evaluations are cached (cache/*.jsonl), so every stage is resumable.
"""
exec(open("harness/runner.py").read())          # v2 machinery: llm_batch, eval_visible, eval_plus, _run_eval, log, TBY
import agent3 as G
import pickle

LOG = "logs/run_v3.log"
EVAL_SELF = "cache/eval_self.jsonl"; _ES = _load_jsonl(EVAL_SELF)
SPLIT3 = G.assign_v3_splits(TASKS)
SEARCH = [t["task_id"] for t in TASKS if SPLIT3[t["task_id"]] == "SEARCH"]
FRESH = [t["task_id"] for t in TASKS if SPLIT3[t["task_id"]] == "FRESH"]
MAX_TOK = 1024; ST_MAX_TOK = 512
PROPOSER = None          # resolved at runtime: host.reasoning_model()
N_PER_ROUND = 2

def _tests_hash(tests):
    return hashlib.sha256(json.dumps(tests, sort_keys=True).encode()).hexdigest()[:12]

def eval_self(items):
    """items: list of (task_id, program, tests). Returns dict key->record (key includes the test-set hash)."""
    jobs = [{"key": A.code_key(t + "|" + _tests_hash(ts), p), "code": p, "tests": ts, "entry_point": TBY[t]["entry_point"]}
            for t, p, ts in items]
    _run_eval("visible", jobs, _ES, EVAL_SELF)
    return {j["key"]: _ES[j["key"]] for j in jobs}

def _req(model, messages, tag, max_tokens=MAX_TOK, temperature=TEMP_AGENT):
    return {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "tag": tag}

# ------------------------------------------------------------------ structured tree (all 16 configurations)
CHAINS = ("repair_vis", "repair_self", "resample")

def structured_tree(model, seed, tids, phase):
    """Returns dict tid -> {"selftests": [...], "chains": {chain: [attempt, ...]}} where attempt =
    {program, text, vis (eval record), self (eval record)}. Attempt 0 (x0) is shared by all chains."""
    p = f"cache/tree_{model.split(':')[-1]}_seed{seed}_{phase}.pkl"
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    tg = f"v3|seed{seed}"
    log(f"[{model} s{seed} {phase}] round 0: x0 + self-tests for {len(tids)} tasks")
    reqs = [_req(model, [{"role": "user", "content": G.default_message(TBY[t])}], f"{tg}|x0") for t in tids]
    reqs += [_req(model, [{"role": "user", "content": G.selftest_message(TBY[t])}], f"{tg}|selftest", ST_MAX_TOK) for t in tids]
    recs = llm_batch(reqs); n = len(tids)
    tree = {}
    for i, t in enumerate(tids):
        x0 = recs[i]; st = recs[n + i]
        tree[t] = {"selftests": G.parse_selftests(st["text"] if st else "", TBY[t]["entry_point"]),
                   "selftest_key": st["key"] if st else None, "chains": {}}
        prog = A.final_program(TBY[t], A.extract_code(x0["text"] if x0 else ""))
        a0 = {"program": prog, "text": x0["text"] if x0 else "", "rec_key": x0["key"] if x0 else None}
        for c in CHAINS: tree[t]["chains"][c] = [dict(a0)]
    _evaluate_new(tree, [(t, c, 0) for t in tids for c in CHAINS])
    for k in (1, 2, 3):
        active = []
        for t in tids:
            for c in CHAINS:
                at = tree[t]["chains"][c]
                if len(at) != k: continue
                use_self = c != "repair_vis"
                if not G.accepted(at[-1]["vis"], at[-1]["self"], use_self): active.append((t, c))
        if not active: break
        reqs = []
        for t, c in active:
            at = tree[t]["chains"][c]
            if c == "resample":
                reqs.append(_req(model, [{"role": "user", "content": G.default_message(TBY[t])}], f"{tg}|resample|a{k}"))
            else:
                msgs = [{"role": "user", "content": G.default_message(TBY[t])}]
                for j, a in enumerate(at):
                    msgs.append({"role": "assistant", "content": a["text"]})
                    msgs.append({"role": "user", "content": G.repair_message(a["vis"]["results"],
                                                                             a["self"]["results"] if c == "repair_self" else None)})
                reqs.append(_req(model, msgs, f"{tg}|{c}|a{k}"))
        log(f"[{model} s{seed} {phase}] round {k}: {len(reqs)} requests")
        recs = llm_batch(reqs)
        for (t, c), r in zip(active, recs):
            prog = A.final_program(TBY[t], A.extract_code(r["text"] if r else ""))
            tree[t]["chains"][c].append({"program": prog, "text": r["text"] if r else "", "rec_key": r["key"] if r else None})
        _evaluate_new(tree, [(t, c, k) for t, c in active])
    pickle.dump(tree, open(p, "wb"))
    return tree

def _evaluate_new(tree, idx):
    vis = eval_visible([(t, tree[t]["chains"][c][k]["program"]) for t, c, k in idx])
    sel = eval_self([(t, tree[t]["chains"][c][k]["program"], TBY[t]["visible_tests"] + tree[t]["selftests"]) for t, c, k in idx])
    for t, c, k in idx:
        a = tree[t]["chains"][c][k]
        a["vis"] = vis[A.code_key(t, a["program"])]
        # self record covers visible + self tests; keep only the self part for scoring
        full = sel[A.code_key(t + "|" + _tests_hash(TBY[t]["visible_tests"] + tree[t]["selftests"]), a["program"])]
        nvis = len(TBY[t]["visible_tests"])
        res = full["results"]
        if len(res) == 1 and res[0]["test"] in ("<module>", "<all>", "<harness>"):
            sres = res
        else:
            sres = res[nvis:]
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
            toks = [_LC[a["rec_key"]] for a in at[:used + 1] if a["rec_key"]]
            rows.append({"model": model, "seed": seed, "task_id": t, "phase": phase, "arm": "structured", "hid": cfg["cid"],
                         "mode": cfg["mode"], "tests": cfg["tests"], "rounds": cfg["rounds"],
                         "program": prog, "program_key": A.code_key(t, prog), "attempts_used": used + 1,
                         "chosen_attempt": best, "n_calls": ncalls, "n_selftests": len(d["selftests"]),
                         "vis_ok_x0": bool(at[0]["vis"]["all_ok"]), "vis_ok": bool(at[best]["vis"]["all_ok"]),
                         "in_tok": sum(r["in_tok"] for r in toks), "out_tok": sum(r["out_tok"] for r in toks)})
    return rows

# ------------------------------------------------------------------ free text (hosted proposer, local agent)
def propose3(seed, model, rnd, meta, n, start_idx):
    got = []; tries = 0
    while len(got) < n and tries < 4 * n:
        reqs = [{"model": PROPOSER, "messages": [{"role": "user", "content": meta}], "temperature": TEMP_PROPOSER,
                 "max_tokens": 600, "tag": f"v3|{model}|seed{seed}|propose|round{rnd}|try{tries + i}"} for i in range(n - len(got))]
        tries += len(reqs)
        for rec in llm_batch(reqs):
            t = A.clean_proposal(rec["text"] if rec else "")
            if A.valid_proposal(t) and t not in [g["text"] for g in got] and t != A.DEFAULT_INSTRUCTION:
                got.append({"hid": f"f{start_idx + len(got):02d}_r{rnd}", "text": t, "round": rnd, "model": model,
                            "seed": seed, "proposer": PROPOSER, "proposal_key": rec["key"]})
    return got

def freetext_episodes3(model, seed, scaffolds, tids, phase):
    reqs, idx = [], []
    for sc in scaffolds:
        for t in tids:
            reqs.append(_req(model, [{"role": "user", "content": A.first_message(TBY[t], sc["text"])}], f"v3|seed{seed}|free|{sc['hid']}"))
            idx.append((sc["hid"], t))
    recs = llm_batch(reqs)
    rows = []
    for (hid, t), rec in zip(idx, recs):
        prog = A.final_program(TBY[t], A.extract_code(rec["text"] if rec else ""))
        rows.append({"model": model, "seed": seed, "task_id": t, "phase": phase, "arm": "freetext", "hid": hid,
                     "program": prog, "program_key": A.code_key(t, prog), "attempts_used": 1, "n_calls": 1,
                     "in_tok": rec["in_tok"] if rec else 0, "out_tok": rec["out_tok"] if rec else 0})
    return rows

def price_texts(items, gguf="gguf/Qwen2.5-7B-Instruct-Q4_0.gguf", out="data/lm_bits_7b.jsonl"):
    """items: list of {id, text}. Teacher-forced -log2 p under the fixed META_PROMPT context (v2 lm_prior.py)."""
    done = _load_jsonl(out, "id") if os.path.exists(out) else {}
    todo = [i for i in items if i["id"] not in done]
    if todo:
        inp = f".tmp/price_{hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]}.jsonl"
        with open(inp, "w") as f:
            for i in todo: f.write(json.dumps(i) + "\n")
        p = subprocess.run([LOCAL_PY, "harness/lm_prior.py", gguf, inp, out], capture_output=True, text=True)
        if p.returncode != 0: log("PRICE FAILED", p.stderr[-600:]); raise RuntimeError(p.stderr[-600:])
        done = _load_jsonl(out, "id")
    return {i["id"]: done[i["id"]]["bits"] for i in items}

def passrate(rows, hid, split_label):
    a = [r["passed"] for r in rows if r["hid"] == hid and TBY[r["task_id"]]["split"] == split_label]
    return sum(a) / max(len(a), 1)

def write_rows(rows, path):
    with open(path, "w") as f:
        for r in rows:
            t = TBY[r["task_id"]]
            f.write(json.dumps(dict(r, source=t["source"], family_topic=t["family_topic"], family_fine=t["family_fine"],
                                    split=t["split"], split3=SPLIT3[r["task_id"]])) + "\n")

# ------------------------------------------------------------------ one model-seed run
def run_one(model, seed):
    tagm = f"{model.split(':')[-1].replace('.gguf','')}_s{seed}"
    done_p = f"data/episodes_v3_{tagm}.jsonl"
    if os.path.exists(done_p): log(f"run {tagm} already complete"); return
    t0 = time.time()
    # 1. structured search phase
    tree = structured_tree(model, seed, SEARCH, "search")
    srows = attach_plus(tree_episodes(model, seed, tree, "search"))
    log(f"[{tagm}] structured search done {time.time()-t0:.0f}s")
    # 2. free text: round 1 (outcome-blind proposals), round 2 (split-A feedback from this run)
    scp = f"data/freetext_scaffolds_v3_{tagm}.jsonl"
    if os.path.exists(scp):
        scaff = [json.loads(l) for l in open(scp)]
    else:
        scaff = propose3(seed, model, 1, A.META_PROMPT, N_PER_ROUND, 0)
    r1 = attach_plus(freetext_episodes3(model, seed, [s for s in scaff if s["round"] == 1], SEARCH, "search"))
    if not any(s["round"] == 2 for s in scaff):
        hist = [(A.DEFAULT_INSTRUCTION, passrate(srows, G.DEFAULT_CID, "A"))] + [(s["text"], passrate(r1, s["hid"], "A")) for s in scaff]
        meta2 = A.feedback_meta_prompt(hist)
        new = propose3(seed, model, 2, meta2, N_PER_ROUND, N_PER_ROUND)
        for s in new: s["feedback_prompt_sha"] = hashlib.sha256(meta2.encode()).hexdigest()[:12]
        scaff += new
        with open(scp, "w") as f:
            for s in scaff: f.write(json.dumps(s) + "\n")
    r2 = attach_plus(freetext_episodes3(model, seed, [s for s in scaff if s["round"] == 2], SEARCH, "search"))
    log(f"[{tagm}] free text search done {time.time()-t0:.0f}s")
    # 3. LM-prior prices of the free-text proposals (7B primary, 3B robustness)
    items = [{"id": f"{tagm}|{s['hid']}", "text": s["text"]} for s in scaff]
    price_texts(items); price_texts(items, "gguf/Qwen2.5-3B-Instruct-Q4_0.gguf", "data/lm_bits_3b.jsonl")
    # 4. selection on the search split only (pre-registered rules), frozen to disk BEFORE the fresh phase
    import certify3 as C3
    sel = C3.select_run(srows + r1 + r2, scaff, tagm)
    with open("results/selections_v3.jsonl", "a") as f:
        f.write(json.dumps(dict(sel, run=tagm, model=model, seed=seed, frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    log(f"[{tagm}] selections frozen: {sel['fresh_freetext']}")
    # 5. fresh (sealed) phase: full structured tree + the selected free-text scaffolds
    ftree = structured_tree(model, seed, FRESH, "fresh")
    frows = attach_plus(tree_episodes(model, seed, ftree, "fresh"))
    fsc = [s for s in scaff if s["hid"] in sel["fresh_freetext"]]
    ffree = attach_plus(freetext_episodes3(model, seed, fsc, FRESH, "fresh"))
    write_rows(srows + r1 + r2 + frows + ffree, done_p)
    log(f"[{tagm}] RUN COMPLETE {time.time()-t0:.0f}s rows={len(srows + r1 + r2 + frows + ffree)} calls={CALLS}")

def run_v3(runs):
    global PROPOSER
    if PROPOSER is None: PROPOSER = host.reasoning_model()
    for m, s in runs:
        try:
            run_one(m, s)
        except Exception as e:
            import traceback; log("RUN FAILED", m, s, repr(e), traceback.format_exc()[-1500:]); raise
