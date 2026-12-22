"""Sandboxed execution of candidate programs for LiveCodeBench problems (v4). Always run as a separate OS process.

  python harness/evaluator4.py hidden  IN.jsonl OUT.jsonl [--workers 12]   # official outcome: all public + private tests
  python harness/evaluator4.py visible IN.jsonl OUT.jsonl [--workers 12]   # given tests only (feedback, self tests, MBR)

hidden  IN rows: {"key", "task_id", "code"}         OUT: {"key", "task_id", "passed", "status", "n_run", "n_tests"}
visible IN rows: {"key", "task_id", "code", "tests"} OUT: {"key", "results": [{"test", "ok", "msg", "got"}], "all_ok"}
  tests: [{"kind": "io", "input", "output"}]  (stdin text, or for functional tasks one JSON argument per line / JSON value)
         [{"kind": "assert", "stmt"}]          (functional tasks only: `assert Solution().f(...) == v`)

Grading follows LiveCodeBench (lcb_runner/evaluation/testing_util.py):
  * stdin: outputs compared line by line after stripping; a differing line passes if both lines parse token-wise as the
    same list of Decimals. Line counts must match.
  * functional: Solution().<func_name>(*[json.loads(line) for line in input.split("\\n")]); a tuple result is turned into a
    list; then compared with == against json.loads(output).
  * the LCB import header is prepended to every program; time limit 6 s per test (CPU time; wall limit 20 s).
Isolation: each stdin test runs in a fresh `python -I` process (so programs that read open(0) work); a functional program
runs all its tests in one fresh process with a per-test timer. Children get RLIMIT_CPU / RLIMIT_AS / RLIMIT_FSIZE limits,
a private temporary working directory, socket connections disabled, and process-spawning / file-removal functions
disabled before the program starts. Hidden-mode evaluation stops at the first failing test (as EvalPlus fast_check).
"""
import argparse, hashlib, json, os, resource, subprocess, sys, tempfile, time
from decimal import Decimal, InvalidOperation
from multiprocessing.pool import ThreadPool

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PY = os.environ.get("PY_EVAL", sys.executable)
TL = float(os.environ.get("EVAL_TL", "6"))      # seconds of CPU time per test
WALL = float(os.environ.get("EVAL_WALL", "20"))  # seconds of wall time per test
MEM = 4 * 1024 ** 3

LCB_HEADER = ("from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\n"
              "from heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\n"
              "from statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\n"
              "from io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\n"
              "import string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\n"
              "import math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\n"
              "import io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n")

_GUARD = r'''
import socket as _s, os as _o, shutil as _sh, subprocess as _sp, sys as _sys
def _blocked(*a, **k): raise OSError("disabled in evaluation sandbox")
for _m in ("connect", "connect_ex", "bind", "sendto", "listen"): setattr(_s.socket, _m, _blocked)
_s.create_connection = _blocked; _s.getaddrinfo = _blocked
for _m in ("system", "kill", "killpg", "fork", "forkpty", "remove", "unlink", "rmdir", "removedirs", "rename",
           "renames", "truncate", "putenv", "chmod", "chown", "execv", "execve", "execvp", "spawnv", "popen"):
    if hasattr(_o, _m): setattr(_o, _m, _blocked)
_sh.rmtree = _blocked; _sh.move = _blocked; _sp.Popen = _blocked; _sp.run = _blocked; _sp.call = _blocked
_sp.check_output = _blocked; _sp.check_call = _blocked
'''

STDIN_STUB = _GUARD + r'''
import runpy
_p = _sys.argv[1]; _sys.argv = [_p]
runpy.run_path(_p, run_name="__main__")
'''

FUNC_STUB = _GUARD + r'''
import json as _j, signal as _sig, traceback as _tb
_p, _tp, _op, _ff = _sys.argv[1], _sys.argv[2], _sys.argv[3], _sys.argv[4] == "1"
_TL = float(_sys.argv[5])
class _TO(Exception): pass
def _h(*a): raise _TO()
_sig.signal(_sig.SIGALRM, _h)
_res = []
def _dump():
    with open(_op, "w") as _f: _j.dump(_res, _f)
try:
    _g = {"__name__": "__sol__"}
    exec(compile(open(_p).read(), "solution.py", "exec"), _g)
except BaseException as e:
    _res.append({"i": -1, "ok": False, "msg": f"{type(e).__name__}: {e}"[:300], "got": "<error:" + type(e).__name__ + ">"})
    _dump(); _sys.exit(0)
_tests = _j.load(open(_tp))
_fn = _tests["func_name"]
import io as _io, contextlib as _cl
for _i, _t in enumerate(_tests["tests"]):
    _buf = _io.StringIO()
    try:
        with _cl.redirect_stdout(_buf):
            if _t["kind"] == "assert":
                _sig.setitimer(_sig.ITIMER_REAL, _TL)
                try:
                    exec(_t["stmt"], _g)
                finally:
                    _sig.setitimer(_sig.ITIMER_REAL, 0)
                _res.append({"i": _i, "ok": True, "msg": "", "got": ""})
                continue
            _args = [_j.loads(x) for x in _t["input"].split("\n")]
            _exp = _j.loads(_t["output"])
            if "Solution" not in _g: raise NameError("class Solution is not defined")
            _meth = getattr(_g["Solution"](), _fn)
            _sig.setitimer(_sig.ITIMER_REAL, _TL)
            try:
                _out = _meth(*_args)
            finally:
                _sig.setitimer(_sig.ITIMER_REAL, 0)
        if isinstance(_out, tuple): _out = list(_out)
        _ok = (_out == _exp)
        try: _got = _j.dumps(_out)
        except Exception: _got = repr(_out)
        _res.append({"i": _i, "ok": bool(_ok), "msg": "" if _ok else f"returned {_got[:200]}", "got": _got[:2000]})
    except _TO:
        _res.append({"i": _i, "ok": False, "msg": f"time limit exceeded ({_TL:.0f} s)", "got": "<timeout>"})
    except AssertionError:
        _msg = "assertion failed"
        try:
            _lhs = _t["stmt"][len("assert"):].split("==")[0].strip()
            _sig.setitimer(_sig.ITIMER_REAL, _TL)
            try:
                _msg = f"assertion failed; left-hand side evaluates to {eval(_lhs, _g)!r}"[:300]
            finally:
                _sig.setitimer(_sig.ITIMER_REAL, 0)
        except BaseException:
            pass
        _res.append({"i": _i, "ok": False, "msg": _msg, "got": "<assert>"})
    except BaseException as e:
        _res.append({"i": _i, "ok": False, "msg": f"{type(e).__name__}: {e}"[:300], "got": "<error:" + type(e).__name__ + ">"})
    if _ff and not _res[-1]["ok"]: break
_dump()
'''


def _limits(cpu):
    def f():
        resource.setrlimit(resource.RLIMIT_CPU, (int(cpu) + 1, int(cpu) + 2))
        resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 ** 2, 64 * 1024 ** 2))
        os.setsid()
    return f


_TASKS = None
import threading
_TLOCK = threading.Lock()
def tasks():
    """Task table, loaded once; built locally and published under a lock (evaluation runs in a thread pool)."""
    global _TASKS
    with _TLOCK:
        if _TASKS is None:
            d = {}
            for p in os.environ.get("CAP_TASKS", os.path.join(ROOT, "data", "tasks_v4.json")).split(":"):
                if os.path.exists(p):
                    for t in json.load(open(p)): d[t["task_id"]] = t
            _TASKS = d
    return _TASKS


def hidden_tests(t):
    d = os.environ.get("CAP_TESTS", os.path.join(ROOT, "data", "lcb_tests"))
    h = json.load(open(os.path.join(d, t["hidden_sha"] + ".json")))
    return t["public_tests"] + h["private"]


def _lines(s):
    return [l.strip() for l in s.strip().split("\n")]


def _dec(line):
    try:
        return [Decimal(x) for x in line.split()]
    except (InvalidOperation, ValueError):
        return None


def stdout_ok(got, exp):
    g, e = _lines(got), _lines(exp)
    if len(g) != len(e): return False
    for a, b in zip(g, e):
        if a == b: continue
        da, db = _dec(a), _dec(b)
        if da is None or db is None or da != db: return False
    return True


def _trunc(s, n):
    s = s if isinstance(s, str) else str(s)
    return s if len(s) <= n else s[:n] + f"... [{len(s) - n} more characters]"


def run_stdin(code, tests, fast_fail):
    out = []
    with tempfile.TemporaryDirectory(prefix="ev_") as d:
        prog = os.path.join(d, "solution.py"); stub = os.path.join(d, "stub.py")
        open(prog, "w").write(LCB_HEADER + code); open(stub, "w").write(STDIN_STUB)
        for t in tests:
            try:
                p = subprocess.run([PY, "-I", stub, prog], input=t["input"].encode(), capture_output=True, cwd=d,
                                   timeout=WALL, preexec_fn=_limits(TL), env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"})
                got = p.stdout.decode("utf-8", errors="replace")
                if p.returncode == 0:
                    ok = stdout_ok(got, t["output"])
                    out.append({"ok": ok, "msg": "" if ok else "your program printed:\n" + _trunc(got.strip(), 200),
                                "got": "\n".join(_lines(got))[:2000]})
                else:
                    err = p.stderr.decode("utf-8", errors="replace").strip().split("\n")
                    if p.returncode in (-9, -24) or (p.returncode < 0 and "CPU" in str(p.returncode)):
                        out.append({"ok": False, "msg": f"time limit exceeded ({TL:.0f} s)", "got": "<timeout>"})
                    else:
                        last = err[-1] if err and err[-1] else f"exit code {p.returncode}"
                        out.append({"ok": False, "msg": "runtime error: " + _trunc(last, 250),
                                    "got": "<error:" + last.split(":")[0][:40] + ">"})
            except subprocess.TimeoutExpired:
                out.append({"ok": False, "msg": f"time limit exceeded ({TL:.0f} s)", "got": "<timeout>"})
            if fast_fail and not out[-1]["ok"]: break
    return out


def run_func(code, func_name, tests, fast_fail):
    with tempfile.TemporaryDirectory(prefix="ev_") as d:
        prog, stub = os.path.join(d, "solution.py"), os.path.join(d, "stub.py")
        tp, op = os.path.join(d, "tests.json"), os.path.join(d, "out.json")
        open(prog, "w").write(LCB_HEADER + code); open(stub, "w").write(FUNC_STUB)
        json.dump({"func_name": func_name, "tests": tests}, open(tp, "w"))
        cpu = min(TL * len(tests) + 5, 900)
        try:
            subprocess.run([PY, "-I", stub, prog, tp, op, "1" if fast_fail else "0", str(TL)], capture_output=True, cwd=d,
                           timeout=min(WALL * len(tests) + 10, 1800), preexec_fn=_limits(cpu),
                           env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"})
            res = json.load(open(op)) if os.path.exists(op) else None
        except subprocess.TimeoutExpired:
            res = None
        except Exception:
            res = None
    if res is None:
        return [{"ok": False, "msg": f"time limit exceeded ({TL:.0f} s)", "got": "<timeout>"}]
    if res and res[0]["i"] == -1:
        return [{"ok": False, "msg": res[0]["msg"], "got": res[0]["got"], "module_error": True}]
    return [{"ok": r["ok"], "msg": r["msg"], "got": r["got"]} for r in res]


def describe(t, tk):
    """Human-readable test line for repair messages."""
    if t["kind"] == "assert": return t["stmt"]
    if tk["kind"] == "functional":
        args = ", ".join(_trunc(x, 120) for x in t["input"].split("\n"))
        return f"{tk['func_name']}({args}) == {_trunc(t['output'], 120)}"
    return "input:\n" + _trunc(t["input"].rstrip("\n"), 300) + "\nexpected output:\n" + _trunc(t["output"].rstrip("\n"), 200)


def run_tests(tk, code, tests, fast_fail):
    if tk["kind"] == "functional":
        return run_func(code, tk["func_name"], tests, fast_fail)
    return run_stdin(code, tests, fast_fail)


def hidden_one(job):
    tk = tasks()[job["task_id"]]
    tests = [dict(x, kind="io") for x in hidden_tests(tk)]
    t0 = time.time()
    try:
        res = run_tests(tk, job["code"], tests, fast_fail=True)
        passed = len(res) == len(tests) and all(r["ok"] for r in res)
        status = "pass" if passed else ("module_error" if res and res[0].get("module_error") else
                                        ("timeout" if res and res[-1]["got"] == "<timeout>" else "fail"))
    except Exception as e:
        passed, status, res = False, f"harness_error:{type(e).__name__}", []
    return {"key": job["key"], "task_id": job["task_id"], "passed": int(passed), "status": status, "n_run": len(res),
            "n_tests": len(tests), "secs": round(time.time() - t0, 2)}


def visible_one(job):
    tk = tasks()[job["task_id"]]
    tests = job["tests"]
    if not tests:
        return {"key": job["key"], "results": [], "all_ok": True}
    try:
        res = run_tests(tk, job["code"], tests, fast_fail=False)
    except Exception as e:
        res = [{"ok": False, "msg": f"harness error {type(e).__name__}", "got": "<harness>"}]
    if len(res) == 1 and res[0].get("module_error"):
        out = [{"test": "<module>", "ok": False, "msg": res[0]["msg"], "got": res[0]["got"]}]
    elif len(res) < len(tests):   # crashed part-way (timeout of the whole process)
        out = [{"test": describe(t, tk), **r} for t, r in zip(tests, res)]
        out += [{"test": describe(t, tk), "ok": False, "msg": f"time limit exceeded ({TL:.0f} s)", "got": "<timeout>"}
                for t in tests[len(res):]]
    else:
        out = [{"test": describe(t, tk), "ok": r["ok"], "msg": r["msg"], "got": r["got"]} for t, r in zip(tests, res)]
    for r in out: r.pop("module_error", None)
    ok = all(r["ok"] for r in out) and len(out) >= len(tests)
    return {"key": job["key"], "results": out, "all_ok": bool(ok)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.inp)]
    fn = hidden_one if a.cmd == "hidden" else visible_one
    with ThreadPool(a.workers) as pool:
        res = list(pool.imap(fn, jobs, chunksize=1))
    with open(a.out + ".tmp", "w") as f:
        for r in res: f.write(json.dumps(r) + "\n")
    os.replace(a.out + ".tmp", a.out)
