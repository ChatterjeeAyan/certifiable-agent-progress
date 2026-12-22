"""Sandboxed execution of candidate solutions for HumanEval+ / MBPP+ (EvalPlus v0.1.10 / v0.2.0).

Usage (always run as a separate OS process, never inside the agent kernel):
  python harness/evaluator.py groundtruth            # computes expected outputs with canonical solutions (cached pickle)
  python harness/evaluator.py plus   IN.jsonl OUT.jsonl [--workers 10]   # official base+plus correctness
  python harness/evaluator.py visible IN.jsonl OUT.jsonl [--workers 10]  # visible example tests only (for repair feedback)

Isolation: every candidate runs in a forked child (evalplus.untrusted_check / our visible runner) with
  * network disabled (socket constructors replaced before fork, inherited by children),
  * evalplus reliability_guard (disables os.kill/system/subprocess/file removal, etc.) inside the child,
  * per-input time limits max(1 s, 4 x canonical time) (EvalPlus defaults) and a global per-task timeout,
  * stdout/stderr swallowed.
"""
import os, sys, json, pickle, time, multiprocessing, socket, hashlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pylib"))

def _blocked(*a, **k):
    raise OSError("network access disabled in evaluation sandbox")
try:
    multiprocessing.set_start_method("fork", force=True)
except RuntimeError:
    pass
# (EVALPLUS_TIMEOUT_PER_TASK left unset: evalplus 0.3.1 compares it as int; default 60 s per task)

CACHE = os.path.join(ROOT, "data", "evalplus_cache")
import evalplus.data.utils as EU
EU.CACHE_DIR = CACHE
from evalplus.data.humaneval import get_human_eval_plus
from evalplus.data.mbpp import get_mbpp_plus
from evalplus.eval import untrusted_check, PASS
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
from evalplus.gen.util import trusted_exec

# network sandbox: applied after library imports (ssl subclasses socket.socket); inherited by forked children
for _m in ("connect", "connect_ex", "bind", "sendto", "listen"):
    setattr(socket.socket, _m, _blocked)
socket.create_connection = _blocked; socket.getaddrinfo = _blocked

GT_PATH = os.path.join(CACHE, "groundtruth.pkl")
_PROBS = None

def problems():
    global _PROBS
    if _PROBS is None:
        P = {}
        for tid, t in get_human_eval_plus().items(): t["dataset"] = "humaneval"; P[tid] = t
        for tid, t in get_mbpp_plus().items(): t["dataset"] = "mbpp"; P[tid] = t
        _PROBS = P
    return _PROBS

def _gt_one(tid):
    p = problems()[tid]
    o = {}
    nn = p["entry_point"] in MBPP_OUTPUT_NOT_NONE_TASKS
    o["base"], o["base_time"] = trusted_exec(p["prompt"] + p["canonical_solution"], p["base_input"], p["entry_point"], record_time=True, output_not_none=nn)
    o["plus"], o["plus_time"] = trusted_exec(p["prompt"] + p["canonical_solution"], p["plus_input"], p["entry_point"], record_time=True, output_not_none=nn)
    return tid, o

def groundtruth(workers=8):
    if os.path.exists(GT_PATH):
        return pickle.load(open(GT_PATH, "rb"))
    P = problems(); out = {}
    with multiprocessing.Pool(workers) as pool:
        for tid, o in pool.imap_unordered(_gt_one, list(P)):
            out[tid] = o
    pickle.dump(out, open(GT_PATH, "wb"))
    return out

_GT = None
def _plus_one(job):
    """job: dict(key, task_id, code). Returns dict(key, base, plus, passed)."""
    global _GT
    if _GT is None: _GT = pickle.load(open(GT_PATH, "rb"))
    p = problems()[job["task_id"]]; g = _GT[job["task_id"]]
    code = job["code"]
    res = {"key": job["key"], "task_id": job["task_id"]}
    try:
        b, _ = untrusted_check(p["dataset"], code, p["base_input"], p["entry_point"], expected=g["base"], atol=p["atol"],
                               ref_time=g["base_time"], fast_check=True, min_time_limit=1.0, gt_time_limit_factor=4.0)
        if b == PASS:
            q, _ = untrusted_check(p["dataset"], code, p["plus_input"], p["entry_point"], expected=g["plus"], atol=p["atol"],
                                   ref_time=g["plus_time"], fast_check=True, min_time_limit=1.0, gt_time_limit_factor=4.0)
        else:
            q = "skipped"
    except Exception as e:  # harness failure counts as failure but is recorded
        b, q = f"harness_error:{type(e).__name__}", "skipped"
    res.update(base=b, plus=q, passed=int(b == PASS and q == PASS))
    return res

# ---------------- visible example tests (the only feedback the repair loop may use) ----------------
_VIS_TEMPLATE = r'''
import math, re, sys
def _eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try: return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
        except Exception: return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and type(a) == type(b) and len(a) == len(b):
        return all(_eq(x, y) for x, y in zip(a, b))
    return a == b
'''

def _vis_child(code, tests, entry, conn):
    import io, contextlib, faulthandler
    from evalplus.eval.utils import reliability_guard
    out = []
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            reliability_guard(maximum_memory_bytes=4 * 1024 ** 3)
            g = {}
            exec(_VIS_TEMPLATE, g)
            try:
                exec(code, g)
            except BaseException as e:
                conn.send([{"test": "<module>", "ok": False, "msg": f"{type(e).__name__}: {e}"[:300]}]); return
            if entry not in g:
                conn.send([{"test": "<module>", "ok": False, "msg": f"NameError: function '{entry}' is not defined"}]); return
            for t in tests:
                try:
                    if t["kind"] == "assert":
                        exec(t["stmt"], g); out.append({"test": t["stmt"], "ok": True, "msg": ""})
                    else:
                        got = eval(t["call"], g); exp = eval(t["expected"], g)
                        ok = bool(g["_eq"](got, exp))
                        out.append({"test": f"{t['call']} == {t['expected']}", "ok": ok,
                                    "msg": "" if ok else f"expected {exp!r}, got {got!r}"[:300]})
                except AssertionError:
                    msg = ""
                    try:
                        # report the actual value of the left-hand call when the assert has the form assert f(...) == v
                        lhs = t["stmt"][len("assert"):].split("==")[0].strip()
                        msg = f"assertion failed; left-hand side evaluates to {eval(lhs, g)!r}"[:300]
                    except BaseException:
                        msg = "assertion failed"
                    out.append({"test": t.get("stmt", t.get("call")), "ok": False, "msg": msg})
                except BaseException as e:
                    out.append({"test": t.get("stmt", t.get("call")), "ok": False, "msg": f"{type(e).__name__}: {e}"[:300]})
        conn.send(out)
    except BaseException as e:
        try: conn.send([{"test": "<harness>", "ok": False, "msg": f"{type(e).__name__}: {e}"[:300]}])
        except BaseException: pass

def _visible_one(job, timeout=6.0):
    a, b = multiprocessing.Pipe(duplex=False)
    pr = multiprocessing.Process(target=_vis_child, args=(job["code"], job["tests"], job["entry_point"], b))
    pr.start(); b.close()
    res = None
    if a.poll(timeout):
        try: res = a.recv()
        except EOFError: res = None
    pr.join(0.5)
    if pr.is_alive(): pr.kill(); pr.join(0.5)
    if res is None:
        res = [{"test": "<all>", "ok": False, "msg": f"Timeout: the example tests did not finish within {timeout:.0f} s"}]
    ok = all(r["ok"] for r in res) and len(res) >= len(job["tests"])
    return {"key": job["key"], "results": res, "all_ok": bool(ok)}

def _map(fn, jobs, workers):
    if not jobs: return []
    # threads in this process; each job forks its own isolated child (Pool workers are daemonic and cannot fork)
    from multiprocessing.pool import ThreadPool
    with ThreadPool(workers) as pool:
        return list(pool.imap(fn, jobs, chunksize=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("inp", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    if a.cmd == "groundtruth":
        t = time.time(); g = groundtruth(a.workers); print(len(g), "tasks", f"{time.time()-t:.1f}s"); sys.exit(0)
    jobs = [json.loads(l) for l in open(a.inp)]
    groundtruth(a.workers)
    fn = _plus_one if a.cmd == "plus" else _visible_one
    res = _map(fn, jobs, a.workers)
    with open(a.out + ".tmp", "w") as f:
        for r in res: f.write(json.dumps(r) + "\n")
    os.replace(a.out + ".tmp", a.out)
