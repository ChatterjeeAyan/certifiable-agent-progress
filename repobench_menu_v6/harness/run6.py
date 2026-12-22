"""Study R6 driver (vLLM offline, greedy). python run6.py AGENT MODEL POOL OUTDIR pilot|main
R6_TP = GPUs per model (default 1), R6_GPU_MEM = memory fraction (default 0.92). Resumable: rerun the same command.
main: for block 0,1,2: all 16 configurations on SEARCH -> selection written with the file hash -> c00 and selected on SEALED."""
import datetime, hashlib, json, os, sys, time
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")   # no CUDA toolkit needed; greedy decoding is unaffected
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import menu6 as M, certs6 as C
REV = {"starcoder2-7b": "bb9afde76d7945da5745592525db122d4d729eb1", "deepseek-6.7b": "ce2207a8bfef3ee92bd7dd4cc31c52cfa0046912", "qwen3coder-30b": "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"}   # Hugging Face revisions
now = lambda: datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def load(fn): return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
def run(tasks, cfgs, fn):
    done = {(r["config"], r["task_id"]): r for r in load(fn)}
    for grp in ([c for c in cfgs if not c["draft"]], [c for c in cfgs if c["draft"]]):
        J = [(c, t) for c in grp for t in tasks if (c["cid"], t["task_id"]) not in done]
        if not J: continue
        pr = []
        for c, t in J:
            dr = done[(M.parent(c["cid"]), t["task_id"])]["line"] if c["draft"] else None
            pr.append(tok.encode(M.build(tok, t, c, dr)))
        t0 = time.time(); O = llm.generate([dict(prompt_token_ids=x) for x in pr], SP); dt = time.time() - t0
        with open(fn, "a") as f:
            for (c, t), x, o in zip(J, pr, O):
                txt = o.outputs[0].text
                r = dict(agent=agent, config=c["cid"], task_id=t["task_id"], env=t["env"], block=t["block"], split=t["split"], success=M.success(txt, t), line=M.first_line(txt), prompt_tokens=len(x), completion_tokens=len(o.outputs[0].token_ids))
                done[(c["cid"], t["task_id"])] = r; f.write(json.dumps(r) + "\n")
        print(now(), fn, len(J), "calls", round(dt), "s", sum(map(len, pr)), "prompt tokens", flush=True)
if __name__ == "__main__":
    agent, model, pool, out, stage = sys.argv[1:6]
    from vllm import LLM, SamplingParams
    rev = None if os.path.isdir(model) else REV[agent]
    llm = LLM(model=model, revision=rev, tokenizer_revision=rev, dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=float(os.environ.get("R6_GPU_MEM", "0.92")), tensor_parallel_size=int(os.environ.get("R6_TP", "1")), enable_prefix_caching=True, seed=0, trust_remote_code=False)
    tok = llm.get_tokenizer(); SP = SamplingParams(temperature=0.0, max_tokens=96)
    P = [json.loads(l) for l in open(pool)]; os.makedirs(out, exist_ok=True)
    if stage == "pilot":
        run([t for t in P if t["split"] == "pilot"], M.CONFIGS, f"{out}/pilot_{agent}.jsonl"); sys.exit()
    for b in (0, 1, 2):
        fn = f"{out}/{agent}_b{b}.jsonl"; B = [t for t in P if t["block"] == b]
        run([t for t in B if t["split"] == "search"], M.CONFIGS, fn); sf = f"{out}/selections_r6.jsonl"
        sel = [s for s in load(sf) if s["agent"] == agent and s["block"] == b]
        if not sel:
            R = [r for r in load(fn) if r["split"] == "search"]; cids, envs, D, S, T = C.matrix(R, "search"); assert len(cids) == 15 and len(R) == 16 * len(T)
            k, L = C.select(cids, D)
            s = dict(agent=agent, block=b, selected=cids[k], L_bet=dict(zip(cids, L)), gain=dict(zip(cids, D.mean(1).tolist())), n_env=len(envs), N=len(T), time_utc=now(), sha256=hashlib.sha256(open(fn, "rb").read()).hexdigest())
            open(sf, "a").write(json.dumps(s) + "\n"); sel = [s]
        print("SELECT", b, sel[0]["selected"], flush=True)
        h = sel[0]["selected"]; need = {"c00", h} | ({M.parent(h)} if M.BY[h]["draft"] else set())
        run([t for t in B if t["split"] == "sealed"], [M.BY[c] for c in sorted(need)], fn)
    print("DONE", now())
