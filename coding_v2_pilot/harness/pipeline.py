"""Full pre-registered pipeline (resumable: all hosted calls and evaluations are cached).
Run inside the analysis kernel after exec(open('harness/runner.py').read()):
    exec(open('harness/pipeline.py').read()); run_all(MODELS, SEEDS)
"""
import pickle, threading

def _bg(fn, *a):
    th = threading.Thread(target=fn, args=a, daemon=True); th.start(); return th

def stage_structured(models, seeds):
    rows = []; threads = []
    for s in seeds:
        p = f"cache/traj_struct_{'_'.join(m.replace(':','_') for m in models)}_seed{s}.pkl"
        if os.path.exists(p):
            tr = pickle.load(open(p, "rb"))
        else:
            tr = structured_trajectories(models, [s]); pickle.dump(tr, open(p, "wb"))
        r = structured_episodes(tr); rows += r
        threads.append(_bg(attach_plus, r))
        log(f"structured seed {s} done: {len(r)} episode rows")
    return rows, threads

def passrate_A(rows, hid):
    a = [r["passed"] for r in rows if r["hid"] == hid and TBY[r["task_id"]]["split"] == "A"]
    return sum(a) / max(len(a), 1)

def stage_freetext(models, seeds, struct_rows, n_per_round=3, sc_path="data/freetext_scaffolds.jsonl"):
    scaff = {}  # (model, seed) -> list
    rows = []
    # round 1
    for m in models:
        for s in seeds:
            scaff[(m, s)] = propose(m, s, 1, A.META_PROMPT, n_per_round, 0)
    r1 = []
    for m in models:
        for s in seeds:
            r1 += freetext_episodes(m, s, scaff[(m, s)])
    attach_plus(r1); rows += r1
    log(f"free-text round 1 done: {len(r1)} rows")
    # round 2: feedback = pass rates on split-A tasks of the default and round-1 scaffolds (same model & seed)
    for m in models:
        for s in seeds:
            hist = [(A.DEFAULT_INSTRUCTION, passrate_A([x for x in struct_rows if x["model"] == m and x["seed"] == s], A.DEFAULT_CID))]
            for sc in scaff[(m, s)]:
                hist.append((sc["text"], passrate_A([x for x in r1 if x["model"] == m and x["seed"] == s], sc["hid"])))
            meta2 = A.feedback_meta_prompt(hist)
            new = propose(m, s, 2, meta2, n_per_round, n_per_round)
            for sc in new: sc["feedback_prompt_sha"] = hashlib.sha256(meta2.encode()).hexdigest()[:12]
            scaff[(m, s)] += new
    r2 = []
    for m in models:
        for s in seeds:
            r2 += freetext_episodes(m, s, [x for x in scaff[(m, s)] if x["round"] == 2])
    attach_plus(r2); rows += r2
    log(f"free-text round 2 done: {len(r2)} rows")
    with open(sc_path, "w") as f:
        for (m, s), L in scaff.items():
            for sc in L: f.write(json.dumps(sc) + "\n")
    return rows, scaff

def assemble(rows, path="data/episodes.jsonl"):
    """raw episode table (one row per model x seed x task x hypothesis); converted to parquet in the analysis env"""
    with open(path, "w") as f:
        for r in rows:
            t = TBY[r["task_id"]]
            f.write(json.dumps(dict(r, source=t["source"], family_topic=t["family_topic"], family_fine=t["family_fine"], split=t["split"])) + "\n")
    return rows

def run_all(models, seeds, n_per_round=3, suffix=""):
    srows, th = stage_structured(models, seeds)
    for t in th: t.join()
    attach_plus(srows)  # no-op when cached
    assemble(srows, f"data/episodes_structured{suffix}.jsonl")
    frows, scaff = stage_freetext(models, seeds, srows, n_per_round, f"data/freetext_scaffolds{suffix}.jsonl")
    df = assemble(srows + frows, f"data/episodes{suffix}.jsonl")
    log(f"ALL DONE rows={len(df)} calls_sent={CALLS}")
    return df
