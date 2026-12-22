"""CPU agent runner: llama.cpp server (continuous batching, per-slot prompt cache) + ALFWorld.
One worker thread per server slot; each worker runs whole episodes and pins its slot (id_slot) so the
KV cache of the growing conversation is reused turn by turn."""
import json, os, subprocess, threading, time, queue, requests
from alfenv import AlfEnv, normalize_action
import scaffold as S

LLAMA_DIR = os.environ.get("LLAMA_DIR", "llamacpp/llama-b12887")

class Server:
    def __init__(self, gguf, n_slots=12, ctx_per_slot=8192, threads=16, port=8089, log="logs/server.log"):
        os.makedirs(os.path.dirname(log), exist_ok=True)
        self.url = f"http://127.0.0.1:{port}"; self.gguf = gguf; self.n_slots = n_slots
        cmd = [f"{LLAMA_DIR}/llama-server", "-m", gguf, "--device", "none", "-ngl", "0", "-t", str(threads),
               "-np", str(n_slots), "-c", str(n_slots * ctx_per_slot), "--port", str(port), "--host", "127.0.0.1",
               "-fa", "on", "--no-webui", "-b", "2048", "-ub", "512", "--cache-reuse", "0", "--metrics"]
        self.proc = subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT)
        s = requests.Session(); s.trust_env = False; self.s = s
        for _ in range(600):
            try:
                if s.get(self.url + "/health", timeout=2).json().get("status") == "ok": break
            except Exception: pass
            if self.proc.poll() is not None: raise RuntimeError("llama-server exited; see " + log)
            time.sleep(1)
        else: raise RuntimeError("server did not start")

    def complete(self, prompt, slot, n_predict=160, temperature=0.0, seed=0):
        sess = requests.Session(); sess.trust_env = False
        r = sess.post(self.url + "/completion", json=dict(prompt=prompt, n_predict=n_predict, temperature=temperature,
                      top_k=1 if temperature == 0 else 0, top_p=1.0, min_p=0.0, seed=seed, cache_prompt=True, id_slot=slot,
                      stop=["<|im_end|>"], samplers=["top_k", "temperature"] if temperature == 0 else ["temperature"]), timeout=600)
        r.raise_for_status(); return r.json()

    def close(self):
        self.proc.terminate()
        try: self.proc.wait(30)
        except Exception: self.proc.kill()

def run_episodes(server, jobs, out_path, max_steps=40, demo_bank=None, log_every=25, max_tokens=160, model_name=None):
    q = queue.Queue()
    for j in jobs: q.put(j)
    lock = threading.Lock(); stats = dict(done=0, succ=0, t0=time.time())
    fout = open(out_path, "a")

    def episode(slot, sid, sc, task):
        t0 = time.time(); env = AlfEnv(task["game"]); init = env.reset()
        prompt = S.episode_prefix(sc, init, task["task_type"], demo_bank)
        turns, steps, invalid, won, ptok, ctok, gtok, end = [], 0, 0, False, 0, 0, 0, "max_steps"
        while steps < max_steps:
            r = server.complete(prompt, slot, n_predict=max_tokens)
            text = r["content"]; tm = r.get("timings", {})
            ptok += tm.get("prompt_n", 0); ctok += r.get("tokens_cached", 0) or 0; gtok += tm.get("predicted_n", 0)
            action = normalize_action(text)
            obs, won, _ = env.step(action) if action else ("Nothing happens.", False, False)
            steps += 1
            if obs.strip() == "Nothing happens.": invalid += 1
            turns.append([text, action, obs[:600]])
            if won: end = "won"; break
            prompt = prompt + text + "<|im_end|>" + S.next_turn(obs)
            if r.get("tokens_evaluated", 0) > 7600: end = "ctx_limit"; break
        env.close()
        return dict(scaffold_id=sid, task_id=task["task_id"], scene=task["scene"], task_type=task["task_type"],
                    success=int(won), steps=steps, invalid=invalid, prompt_tokens_processed=ptok, gen_tokens=gtok,
                    final_ctx_tokens=r.get("tokens_evaluated", 0), wall_s=round(time.time() - t0, 2), end=end,
                    model=model_name or os.path.basename(server.gguf), transcript=turns)

    def worker(slot):
        while True:
            try: job = q.get_nowait()
            except queue.Empty: return
            for attempt in range(3):
                try: rec = episode(slot, *job); break
                except Exception as e:
                    rec = None; err = repr(e); time.sleep(5)
            if rec is None:
                with lock: print("EPISODE FAILED", job[0], job[2]["task_id"], err, flush=True)
                continue
            with lock:
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                stats["done"] += 1; stats["succ"] += rec["success"]
                if stats["done"] % log_every == 0:
                    el = time.time() - stats["t0"]
                    print(f"[{time.strftime('%H:%M:%S')}] done {stats['done']}/{len(jobs)} succ={stats['succ']/stats['done']:.3f} "
                          f"{el/stats['done']:.2f}s/ep", flush=True)

    ths = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(server.n_slots)]
    for t in ths: t.start()
    for t in ths: t.join()
    fout.close()
    return stats
