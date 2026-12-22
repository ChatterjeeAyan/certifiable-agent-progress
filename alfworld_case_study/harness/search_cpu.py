"""CPU driver (llama.cpp). Subcommands: pilot | propose | evaluate.
  proposals + description lengths: llama-cpp-python (exact temperature-1 sampling; log p recorded token by token)
  agent episodes: llama-server with N parallel slots (greedy decoding)
"""
import argparse, json, os, random, sys, time, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import scaffold as S

DATA = "data"; SC_PATH = f"{DATA}/scaffolds.jsonl"; EP_PATH = f"{DATA}/episodes.jsonl"
from search import HUMAN_REACT, load_jsonl, feedback_prompt

class Scorer:
    def __init__(self, gguf, n_ctx=6144, threads=16):
        from llama_cpp import Llama
        self.llm = Llama(model_path=gguf, n_ctx=n_ctx, n_threads=threads, n_batch=512, logits_all=True, verbose=False)
        self.gguf = gguf
        self.im_end = self.tok("<|im_end|>")[0]
    def tok(self, s):
        return self.llm.tokenize(s.encode("utf-8"), add_bos=False, special=True)
    def detok(self, t):
        return self.llm.detokenize(t).decode("utf-8", errors="replace")
    def _lsm(self, row):
        row = row.astype(np.float64); m = row.max(); return row - (m + np.log(np.exp(row - m).sum()))
    def logprob(self, prefix, cont):
        """exact teacher-forced log p(cont | prefix) in nats."""
        self.llm.reset(); self.llm.eval(prefix + cont)
        sc = self.llm.scores
        lp = [self._lsm(sc[len(prefix) - 1 + i])[t] for i, t in enumerate(cont)]
        return float(np.sum(lp)), lp
    def sample(self, prefix, rng, max_tokens=400):
        """pure ancestral sampling at temperature 1 (no top-k/top-p); returns tokens (incl. stop) and log p (nats)."""
        self.llm.reset(); self.llm.eval(prefix)
        out, lp = [], 0.0
        for _ in range(max_tokens):
            l = self._lsm(self.llm.scores[self.llm.n_tokens - 1]); p = np.exp(l); p /= p.sum()
            t = int(rng.choice(len(p), p=p)); out.append(t); lp += float(l[t])
            if t == self.im_end or t == self.llm.token_eos(): return out, lp, "stop"
            self.llm.eval([t])
        return out, lp, "length"

def meta_tokens(Sc, prompt=S.META_PROMPT):
    return Sc.tok(S.meta_prefix(prompt))

def add_scaffold(sid, text, tokens, bits, rnd, origin, model, extra=None):
    rec = dict(scaffold_id=sid, round=rnd, origin=origin, text=text, n_tokens=len(tokens), bits=bits,
               parsed=S.parse_scaffold(text), model=model, **(extra or {}))
    with open(SC_PATH, "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"{sid}: bits={bits:.1f} ntok={len(tokens)} reasoning={rec['parsed']['reasoning']} ex={rec['parsed']['examples']}", flush=True)

def cmd_propose(a):
    Sc = Scorer(a.gguf, threads=a.threads); model = os.path.basename(a.gguf)
    pre0 = meta_tokens(Sc)
    have = {s["scaffold_id"]: s for s in load_jsonl(SC_PATH)}
    for sid, txt, origin in (("h000_baseline", S.DEFAULT_BASELINE, "fixed_baseline"), ("h001_human", HUMAN_REACT, "fixed_human")):
        if sid not in have:
            toks = Sc.tok(txt) + [Sc.im_end]; nats, _ = Sc.logprob(pre0, toks)
            add_scaffold(sid, txt, toks, -nats / math.log(2), 0, origin, model)
    have = {s["scaffold_id"]: s for s in load_jsonl(SC_PATH)}
    if a.round == 1:
        pre = pre0
    else:
        splits = json.load(open(f"{DATA}/splits.json"))
        fp = feedback_prompt(have, load_jsonl(EP_PATH), splits)
        open(f"{DATA}/feedback_prompt_round{a.round}.txt", "w").write(fp)
        pre = meta_tokens(Sc, fp)
    rng = np.random.default_rng(1000 + a.round)
    seen = {s["text"] for s in have.values()}; idx = len(have); got = 0; tries = 0
    rej = open(f"{DATA}/rejected_proposals.jsonl", "a")
    while got < a.n and tries < a.n * 4:
        tries += 1
        toks, lp_sample, fin = Sc.sample(pre, rng)
        text = Sc.detok(toks[:-1] if fin == "stop" else toks).strip()
        p = S.parse_scaffold(text)
        if fin != "stop" or not p["valid"] or text in seen:
            rej.write(json.dumps(dict(round=a.round, reason=fin if fin != "stop" else ("dup" if text in seen else "format"), text=text)) + "\n"); continue
        # description length under the FIXED round-0 meta-prompt (prior does not depend on data)
        if a.round == 1:
            bits = -lp_sample / math.log(2)
        else:
            nats, _ = Sc.logprob(pre0, toks); bits = -nats / math.log(2)
        add_scaffold(f"h{idx:03d}_r{a.round}", text, toks, bits, a.round, "llm_proposal", model,
                     dict(sampling_logprob_bits=-lp_sample / math.log(2)))
        seen.add(text); idx += 1; got += 1
    print("accepted", got, "tries", tries)

def cmd_evaluate(a):
    from engine_batch import BatchLM, run_episodes
    pool = json.load(open(f"{DATA}/task_pool.json"))
    bank = json.load(open(f"{DATA}/demo_bank.json"))
    scs = load_jsonl(SC_PATH)
    if a.ids != "all":
        want = set(a.ids.split(",")); scs = [s for s in scs if s["scaffold_id"] in want or f"r{s['round']}" in want]
    done = {(e["scaffold_id"], e["task_id"]) for e in load_jsonl(a.out)}
    jobs = [(s["scaffold_id"], s["parsed"], t) for s in scs for t in pool if (s["scaffold_id"], t["task_id"]) not in done]
    random.Random(0).shuffle(jobs)
    print(f"[{time.strftime('%H:%M:%S')}] evaluating {len(jobs)} episodes for {len(scs)} scaffolds", flush=True)
    lm = BatchLM(a.gguf, n_seq=a.slots, threads=a.threads)
    st = run_episodes(lm, jobs, a.out, demo_bank=bank, log_every=a.log_every)
    print(st)
    print(f"[{time.strftime('%H:%M:%S')}] finished", flush=True)

def cmd_pilot(a):
    from engine_batch import BatchLM, run_episodes
    pool = json.load(open(f"{DATA}/task_pool.json")); rng = random.Random(5); rng.shuffle(pool)
    bank = json.load(open(f"{DATA}/demo_bank.json"))
    lm = BatchLM(a.gguf, n_seq=a.slots, threads=a.threads)
    print("tokenize check", lm.tokenize("<|im_start|>user\nhi<|im_end|>"), lm.im_end, lm.stops)
    jobs = [(f"pilot_{name}", S.parse_scaffold(txt), t) for name, txt in (("human", HUMAN_REACT), ("baseline", S.DEFAULT_BASELINE)) for t in pool[: a.max_tasks]]
    st = run_episodes(lm, jobs, f"{DATA}/pilot_{os.path.basename(a.gguf)}_np{a.slots}.jsonl", demo_bank=bank, log_every=6)
    print("pilot", st, "s/ep", round(st["wall"] / max(st["done"], 1), 2), "dec tok/s", round(st["dec_tokens"] / st["wall"], 1))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd"); p.add_argument("--gguf", default="gguf/Qwen2.5-7B-Instruct-Q4_0.gguf")
    p.add_argument("--round", type=int, default=1); p.add_argument("--n", type=int, default=8)
    p.add_argument("--ids", default="all"); p.add_argument("--slots", type=int, default=12)
    p.add_argument("--threads", type=int, default=16); p.add_argument("--max_tasks", type=int, default=12)
    p.add_argument("--log_every", type=int, default=25); p.add_argument("--out", default=EP_PATH)
    a = p.parse_args()
    dict(propose=cmd_propose, evaluate=cmd_evaluate, pilot=cmd_pilot)[a.cmd](a)
