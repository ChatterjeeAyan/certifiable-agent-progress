"""Local continuous-batching chat generation on llama.cpp (CPU), used when hosted calls are unavailable.
  <venv python> harness/local_engine.py GGUF IN.jsonl OUT.jsonl [--n_seq 32] [--threads 16]
IN rows: {"key", "messages": [{"role","content"}...], "temperature", "max_tokens"}.
OUT rows: {"key", "text", "stop_reason", "in_tok", "out_tok"}.
Sampling (llama.cpp C sampler chain): top-k 100 -> temperature -> categorical draw, RNG seeded by sha256(key), so
each request is reproducible and distinct replicates (different keys) are independent draws.
Qwen2.5 ChatML template with the default Qwen system prompt.
"""
import ctypes, hashlib, json, math, os, sys, time, argparse
from collections import deque
import numpy as np
import llama_cpp as L

SYS = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

def render(messages):
    s = f"<|im_start|>system\n{SYS}<|im_end|>\n"
    for m in messages:
        s += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    return s + "<|im_start|>assistant\n"

class Engine:
    def __init__(self, gguf, n_seq=32, ctx_per_seq=4096, threads=16, n_batch=2048):
        L.llama_backend_init()
        mp = L.llama_model_default_params(); mp.n_gpu_layers = int(__import__("os").environ.get("N_GPU_LAYERS", "0"))  # -1 = offload all layers to GPU
        self.model = L.llama_model_load_from_file(gguf.encode(), mp); assert self.model
        self.vocab = L.llama_model_get_vocab(self.model); self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        cp = L.llama_context_default_params()
        cp.n_ctx = n_seq * ctx_per_seq; cp.n_batch = n_batch; cp.n_ubatch = 512; cp.n_seq_max = n_seq
        cp.n_threads = threads; cp.n_threads_batch = threads; cp.kv_unified = False
        self.ctx = L.llama_init_from_model(self.model, cp); assert self.ctx
        self.mem = L.llama_get_memory(self.ctx); self.n_seq = n_seq; self.ctx_per_seq = ctx_per_seq
        self.im_end = self.tokenize("<|im_end|>")[0]
        self.stops = {self.im_end, L.llama_vocab_eos(self.vocab)}

    def tokenize(self, text):
        b = text.encode("utf-8"); n = len(b) + 16; buf = (L.llama_token * n)()
        k = L.llama_tokenize(self.vocab, b, len(b), buf, n, False, True); assert k >= 0, k
        return list(buf[:k])

    def detok(self, toks):
        out = b""; buf = ctypes.create_string_buffer(256)
        for t in toks:
            k = L.llama_token_to_piece(self.vocab, t, buf, 256, 0, False); out += buf.raw[:k]
        return out.decode("utf-8", errors="replace")

    def decode(self, items):
        total = sum(len(t) for _, t, _, _ in items)
        batch = L.llama_batch_init(total, 0, 1); i = 0; idx = {}
        for sid, toks, pos0, want in items:
            for j, t in enumerate(toks):
                batch.token[i] = t; batch.pos[i] = pos0 + j; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = sid
                last = (j == len(toks) - 1) and want; batch.logits[i] = 1 if last else 0
                if last: idx[sid] = i
                i += 1
        batch.n_tokens = total
        rc = L.llama_decode(self.ctx, batch)
        L.llama_batch_free(batch)
        if rc != 0: raise RuntimeError(f"llama_decode rc={rc}")
        return idx

    def clear(self, sid):
        L.llama_memory_seq_rm(self.mem, sid, -1, -1)

def make_sampler(temp, seed, top_k=100):
    ch = L.llama_sampler_chain_init(L.llama_sampler_chain_default_params())
    if temp <= 0:
        L.llama_sampler_chain_add(ch, L.llama_sampler_init_greedy())
    else:
        L.llama_sampler_chain_add(ch, L.llama_sampler_init_top_k(top_k))
        L.llama_sampler_chain_add(ch, L.llama_sampler_init_temp(temp))
        L.llama_sampler_chain_add(ch, L.llama_sampler_init_dist(seed))
    return ch

def run(eng, reqs, out_path, prefill_budget=1536, log_every=200):
    queue = deque(reqs); free = list(range(eng.n_seq)); act = {}
    fout = open(out_path, "a"); n_done = 0; t0 = time.time(); ntok = 0
    def start(sid):
        r = queue.popleft()
        toks = eng.tokenize(render(r["messages"]))
        mt = int(r.get("max_tokens", 1024))
        if len(toks) + mt > eng.ctx_per_seq: toks = toks[-(eng.ctx_per_seq - mt):]
        seed = int(hashlib.sha256(r["key"].encode()).hexdigest()[:8], 16)
        act[sid] = dict(r=r, pending=toks, n_past=0, gen=[], mode="prefill", smp=make_sampler(float(r.get("temperature", 0.8)), seed),
                        in_tok=len(toks), mt=mt)
    def finish(sid, reason):
        nonlocal n_done
        e = act.pop(sid)
        fout.write(json.dumps({"key": e["r"]["key"], "text": eng.detok(e["gen"]), "stop_reason": reason,
                               "in_tok": e["in_tok"], "out_tok": len(e["gen"])}) + "\n"); fout.flush()
        L.llama_sampler_free(e["smp"]); eng.clear(sid); free.append(sid); n_done += 1
        if n_done % log_every == 0:
            el = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{len(reqs)} {el/n_done:.2f}s/req tok/s={ntok/el:.0f}", flush=True)
    while act or queue:
        while free and queue: start(free.pop())
        items = []; budget = prefill_budget
        for sid, e in act.items():
            if e["mode"] == "gen": items.append((sid, [e["gen"][-1]], e["n_past"], True))
        for sid, e in act.items():
            if e["mode"] == "prefill" and budget > 0:
                ch = e["pending"][:budget]; items.append((sid, ch, e["n_past"], len(ch) == len(e["pending"]))); budget -= len(ch)
        res = eng.decode(items); ntok += sum(len(t) for _, t, _, _ in items)
        for sid, toks, _, want in items:
            e = act[sid]; e["n_past"] += len(toks)
            if e["mode"] == "prefill":
                e["pending"] = e["pending"][len(toks):]
                if not want: continue
                e["mode"] = "gen"
            t = int(L.llama_sampler_sample(e["smp"], eng.ctx, res[sid]))
            if t in eng.stops: finish(sid, "end_turn"); continue
            e["gen"].append(t)
            if len(e["gen"]) >= e["mt"]: finish(sid, "max_tokens")
    fout.close()
    return dict(n=n_done, wall=time.time() - t0, tok=ntok)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("gguf"); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--n_seq", type=int, default=32); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=4096); a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try: done.add(json.loads(l)["key"])
            except Exception: pass
    reqs = [r for r in map(json.loads, open(a.inp)) if r["key"] not in done]
    if reqs:
        eng = Engine(a.gguf, n_seq=a.n_seq, ctx_per_seq=a.ctx, threads=a.threads)
        print(json.dumps(run(eng, reqs, a.out)), flush=True)
