"""Continuous-batching ReAct agent runner on MLX with per-episode KV-cache reuse."""
import json, os, time, math, traceback
from collections import deque
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler
from alfenv import AlfEnv, normalize_action
import scaffold as S

class Engine:
    def __init__(self, path, max_tokens=160, batch=16):
        self.path = path
        self.model, self.tok = load(path)
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        eos = self.tok.eos_token_id
        self.stops = [[self.im_end]] + ([[eos]] if (eos is not None and eos != self.im_end) else [])
        self.batch = batch
        self.max_tokens = max_tokens
        self.assistant_prefix = "<think>\n\n</think>\n\n" if "qwen3" in path.lower() else ""
        t = self.encode("<|im_start|>user\nhi<|im_end|>")
        assert t[0] == self.tok.convert_tokens_to_ids("<|im_start|>") and t[-1] == self.im_end, t

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def new_gen(self, max_tokens=None, sampler=None):
        return BatchGenerator(self.model, max_tokens=max_tokens or self.max_tokens, stop_tokens=self.stops,
                              sampler=sampler, completion_batch_size=self.batch,
                              prefill_batch_size=min(self.batch, 8), prefill_step_size=2048)

    # ---------- scoring ----------
    def logprob(self, prefix_tokens, cont_tokens):
        """sum_t log p(cont_t | prefix, cont_<t) in nats, plus per-token list."""
        x = mx.array([prefix_tokens + cont_tokens])
        logits = self.model(x)[0, len(prefix_tokens) - 1: -1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tok = mx.array(cont_tokens)
        per = mx.take_along_axis(lp, tok[:, None], axis=-1)[:, 0]
        mx.eval(per)
        per = per.tolist()
        return float(sum(per)), per

    # ---------- free sampling (proposals) ----------
    def sample(self, prompt_tokens, n, temp=1.0, max_tokens=400, seed=0):
        mx.random.seed(seed)
        gen = self.new_gen(max_tokens=max_tokens, sampler=make_sampler(temp=temp))
        uids = gen.insert([list(prompt_tokens) for _ in range(n)])
        out = {u: [] for u in uids}; fin = {}
        while len(fin) < n:
            for r in gen.next_generated():
                out[r.uid].append(r.token)
                if r.finish_reason: fin[r.uid] = r.finish_reason
        gen.close()
        return [(out[u], fin[u]) for u in uids]

class Episode:
    __slots__ = ("sid", "sc", "task", "env", "all_tokens", "pending", "cache", "gen", "turns", "steps",
                 "invalid", "won", "t0", "prompt_tok", "gen_tok", "done_reason")

def run_episodes(engine, jobs, out_path, concurrency=16, max_steps=40, demo_bank=None, log_every=20, max_ctx=14000):
    """jobs: list of (scaffold_id, parsed_scaffold, task_dict). Appends one JSON line per finished episode."""
    gen = engine.new_gen()  # greedy decoding
    queue = deque(jobs)
    active = {}
    n_done = 0; t_start = time.time(); n_succ = 0
    fout = open(out_path, "a")

    def submit(ep):
        uid = gen.insert([ep.pending], caches=[ep.cache])[0]
        ep.gen = []
        active[uid] = ep

    def finish(ep, reason):
        nonlocal n_done, n_succ
        ep.done_reason = reason
        rec = dict(scaffold_id=ep.sid, task_id=ep.task["task_id"], scene=ep.task["scene"],
                   task_type=ep.task["task_type"], success=int(ep.won), steps=ep.steps, invalid=ep.invalid,
                   prompt_tokens=ep.prompt_tok, gen_tokens=ep.gen_tok, ctx_tokens=len(ep.all_tokens),
                   wall_s=round(time.time() - ep.t0, 2), end=reason, model=os.path.basename(engine.path),
                   transcript=ep.turns)
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        ep.cache = None; ep.env.close()
        n_done += 1; n_succ += int(ep.won)
        if n_done % log_every == 0:
            el = time.time() - t_start
            print(f"[{time.strftime('%H:%M:%S')}] done {n_done}/{len(jobs)} succ={n_succ/n_done:.3f} "
                  f"{el/n_done:.2f}s/ep active={len(active)}", flush=True)

    def start(sid, sc, task):
        ep = Episode(); ep.sid, ep.sc, ep.task = sid, sc, task
        ep.t0 = time.time(); ep.turns = []; ep.steps = 0; ep.invalid = 0; ep.won = False
        ep.prompt_tok = 0; ep.gen_tok = 0
        ep.env = AlfEnv(task["game"])
        init = ep.env.reset()
        ep.pending = engine.encode(S.episode_prefix(sc, init, task["task_type"], demo_bank, engine.assistant_prefix))
        ep.all_tokens = []
        ep.cache = None
        submit(ep)

    while queue or active:
        while len(active) < concurrency and queue:
            start(*queue.popleft())
        for r in gen.next_generated():
            ep = active.get(r.uid)
            if ep is None: continue
            ep.gen.append(r.token)
            if not r.finish_reason: continue
            del active[r.uid]
            ep.cache = r.prompt_cache
            ep.prompt_tok += len(ep.pending); ep.gen_tok += len(ep.gen)
            ep.all_tokens = ep.all_tokens + ep.pending + ep.gen
            offset = ep.cache[0].offset
            text_toks = ep.gen[:-1] if (ep.gen and ep.gen[-1] in (s[0] for s in engine.stops)) else ep.gen
            text = engine.tok.decode(text_toks)
            action = normalize_action(text)
            obs, won, _ = ep.env.step(action) if action else ("Nothing happens.", False, False)
            ep.steps += 1
            if obs.strip() == "Nothing happens.": ep.invalid += 1
            ep.turns.append([text, action, obs[:600]])
            if won:
                ep.won = True; finish(ep, "won"); continue
            if ep.steps >= max_steps:
                finish(ep, "max_steps"); continue
            tail = ep.all_tokens[offset:]
            if r.finish_reason != "stop":
                tail = tail + [engine.im_end]
            ep.all_tokens = ep.all_tokens[:offset] + tail  # keep bookkeeping consistent
            nxt = engine.encode(S.next_turn(obs, engine.assistant_prefix))
            ep.all_tokens = ep.all_tokens + nxt
            ep.pending = tail + nxt
            # the next prompt is everything not yet in the cache
            ep.all_tokens = ep.all_tokens[:offset]
            if offset + len(ep.pending) > max_ctx:
                finish(ep, "ctx_limit"); continue
            submit(ep)
    gen.close(); fout.close()
    return n_done
