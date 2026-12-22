"""In-process continuous-batching ReAct runner on llama.cpp (CPU), no sockets needed.
Each concurrent episode owns one KV sequence id; its token history only grows, so every turn only the new
tokens (previous stop token + observation turn) are decoded. Greedy decoding (argmax)."""
import ctypes, json, os, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import llama_cpp as L
from alfenv import AlfEnv, normalize_action
import scaffold as S

class BatchLM:
    def __init__(self, gguf, n_seq=12, ctx_total=None, threads=16, n_batch=2048):
        L.llama_backend_init()
        mp = L.llama_model_default_params(); mp.n_gpu_layers = int(__import__("os").environ.get("N_GPU_LAYERS", "0"))  # -1 = offload all layers to GPU
        self.model = L.llama_model_load_from_file(gguf.encode(), mp)
        assert self.model, "model load failed"
        self.vocab = L.llama_model_get_vocab(self.model)
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        cp = L.llama_context_default_params()
        cp.n_ctx = ctx_total or n_seq * 8192; cp.n_batch = n_batch; cp.n_ubatch = 512
        cp.n_seq_max = n_seq; cp.n_threads = threads; cp.n_threads_batch = threads; cp.kv_unified = False  # per-sequence KV streams: attention cost ~ own context only
        self.ctx = L.llama_init_from_model(self.model, cp)
        assert self.ctx, "context init failed"
        self.mem = L.llama_get_memory(self.ctx)
        self.n_seq = n_seq; self.n_batch = n_batch; self.gguf = gguf
        self.im_end = self.tokenize("<|im_end|>")[0]
        self.stops = {self.im_end, L.llama_vocab_eos(self.vocab)}

    def tokenize(self, text):
        b = text.encode("utf-8"); n = len(b) + 16
        buf = (L.llama_token * n)()
        k = L.llama_tokenize(self.vocab, b, len(b), buf, n, False, True)
        assert k >= 0, k
        return list(buf[:k])

    def detok(self, toks):
        out = b""; buf = ctypes.create_string_buffer(256)
        for t in toks:
            k = L.llama_token_to_piece(self.vocab, t, buf, 256, 0, True)
            out += buf.raw[:k]
        return out.decode("utf-8", errors="replace")

    def decode(self, items):
        """items: list of (seq_id, tokens, pos0, want_logits). Returns {seq_id: argmax token} for want_logits."""
        total = sum(len(t) for _, t, _, _ in items)
        batch = L.llama_batch_init(total, 0, 1)
        i = 0; out_idx = {}
        for sid, toks, pos0, want in items:
            for j, t in enumerate(toks):
                batch.token[i] = t; batch.pos[i] = pos0 + j; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = sid
                last = (j == len(toks) - 1) and want
                batch.logits[i] = 1 if last else 0
                if last: out_idx[sid] = i
                i += 1
        batch.n_tokens = total
        rc = L.llama_decode(self.ctx, batch)
        res = {}
        if rc == 0:
            for sid, bi in out_idx.items():
                ptr = L.llama_get_logits_ith(self.ctx, bi)
                res[sid] = int(np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).argmax())
        L.llama_batch_free(batch)
        if rc != 0: raise RuntimeError(f"llama_decode rc={rc}")
        return res

    def clear(self, sid):
        L.llama_memory_seq_rm(self.mem, sid, -1, -1)

class Ep:
    pass

import threading
ENV_LOCK = threading.Lock()  # textworld/tatsu parsing is not thread-safe

def _make_env(task):
    with ENV_LOCK:
        env = AlfEnv(task["game"]); init = env.reset(); return env, init

def run_episodes(lm, jobs, out_path, max_steps=40, demo_bank=None, log_every=25, max_tokens=160,
                 max_ctx=7800, prefill_budget=1024, model_name=None):
    queue = deque(jobs); free = list(range(lm.n_seq)); active = {}
    pool = ThreadPoolExecutor(max_workers=1); prefetch = deque()
    fout = open(out_path, "a"); n_done = n_succ = 0; t_start = time.time()
    tok_dec = 0

    def refill_prefetch():
        while queue and len(prefetch) < lm.n_seq:
            job = queue.popleft(); prefetch.append((job, pool.submit(_make_env, job[2])))

    def start(sid):
        (scid, sc, task), fut = prefetch.popleft()
        env, init = fut.result()
        e = Ep(); e.sid, e.scid, e.sc, e.task, e.env = sid, scid, sc, task, env
        e.t0 = time.time(); e.turns = []; e.steps = e.invalid = 0; e.won = False
        e.pending = lm.tokenize(S.episode_prefix(sc, init, task["task_type"], demo_bank))
        e.n_past = 0; e.gen = []; e.mode = "prefill"; e.ptok = 0; e.gtok = 0
        active[sid] = e

    def finish(e, reason):
        nonlocal n_done, n_succ
        rec = dict(scaffold_id=e.scid, task_id=e.task["task_id"], scene=e.task["scene"], task_type=e.task["task_type"],
                   success=int(e.won), steps=e.steps, invalid=e.invalid, prompt_tokens=e.ptok, gen_tokens=e.gtok,
                   ctx_tokens=e.n_past, wall_s=round(time.time() - e.t0, 2), end=reason,
                   model=model_name or os.path.basename(lm.gguf), transcript=e.turns)
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        with ENV_LOCK: e.env.close()
        lm.clear(e.sid); del active[e.sid]; free.append(e.sid)
        n_done += 1; n_succ += int(e.won)
        if n_done % log_every == 0:
            el = time.time() - t_start
            print(f"[{time.strftime('%H:%M:%S')}] done {n_done}/{len(jobs)} succ={n_succ/n_done:.3f} {el/n_done:.2f}s/ep "
                  f"dec_tok/s={tok_dec/el:.0f} active={len(active)}", flush=True)

    def end_turn(e, stopped):
        text = lm.detok(e.gen)
        action = normalize_action(text)
        with ENV_LOCK:
            obs, won, _ = e.env.step(action) if action else ("Nothing happens.", False, False)
        e.steps += 1
        if obs.strip() == "Nothing happens.": e.invalid += 1
        e.turns.append([text, action, obs[:600]])
        if won: e.won = True; finish(e, "won"); return
        if e.steps >= max_steps: finish(e, "max_steps"); return
        e.pending = [lm.im_end] + lm.tokenize(S.next_turn(obs)); e.gen = []; e.mode = "prefill"
        if e.n_past + len(e.pending) + max_tokens > max_ctx: finish(e, "ctx_limit")

    refill_prefetch()
    while active or prefetch or queue:
        while free and prefetch:
            start(free.pop()); refill_prefetch()
        items = []; budget = prefill_budget
        for sid, e in active.items():
            if e.mode == "gen":
                items.append((sid, [e.gen[-1]], e.n_past, True))
        for sid, e in active.items():
            if e.mode == "prefill" and budget > 0:
                chunk = e.pending[:budget]; done_all = len(chunk) == len(e.pending)
                items.append((sid, chunk, e.n_past, done_all)); budget -= len(chunk)
        if not items: continue
        res = lm.decode(items)
        tok_dec += sum(len(t) for _, t, _, _ in items)
        for sid, toks, pos0, want in items:
            e = active[sid]; e.n_past += len(toks)
            if e.mode == "prefill":
                e.pending = e.pending[len(toks):]; e.ptok += len(toks)
                if not want: continue
                e.mode = "gen"
            t = res[sid]
            if t in lm.stops:
                end_turn(e, True); continue
            e.gen.append(t); e.gtok += 1
            if len(e.gen) >= max_tokens:
                # the last generated token has not been fed yet; feed it with the stop token next turn
                e.pending_extra = e.gen[-1]
                text_tail = e.gen[-1]
                e.n_past += 0
                # feed the dangling token now so the KV cache stays consistent
                lm.decode([(sid, [text_tail], e.n_past, False)]); e.n_past += 1
                end_turn(e, False)
    pool.shutdown(); fout.close()
    return dict(done=n_done, succ=n_succ, wall=time.time() - t_start, dec_tokens=tok_dec)
