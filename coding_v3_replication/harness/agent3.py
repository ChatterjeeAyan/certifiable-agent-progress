"""v3 replication: structured knob space, self-generated tests, repair / resample messages, splits.

Structured knob space (pre-registered in prereg/preregistration_v3.md), K = 16, uniform prior, b = log2 16 = 4 bits:
  mode   in {repair, resample}  : what an extra attempt is. repair = continue the conversation with the failing tests;
                                  resample = a fresh independent sample of the same first message.
  tests  in {vis, self}         : trigger/feedback tests. vis = all example tests from the problem statement.
                                  self = example tests + up to 5 assert tests the model wrote BEFORE seeing any solution
                                  (one extra call per task, shared by all 'self' configurations).
  rounds in {0, 1, 2, 3}        : maximum number of extra attempts.
An attempt is accepted (the loop stops) when it passes every trigger test. Returned program = the attempt with the
largest score (n visible tests passed, n self tests passed [self only]) among the attempts made; ties -> earliest.
The first attempt is the default sample x0 shared by all 16 configurations (common random numbers); configurations
with rounds = 0 are therefore the default system. Default h0 = (repair, vis, 0) = one call with the v2 default prompt.
"""
import re, json, hashlib, ast
import agent as A   # v2 module: DEFAULT_INSTRUCTION, first_message, extract_code, final_program, code_key, META_PROMPT

MODES = ("repair", "resample"); TESTS = ("vis", "self"); ROUNDS = (0, 1, 2, 3)
K = len(MODES) * len(TESTS) * len(ROUNDS)
B_STRUCT = 4.0                     # log2 16
DEFAULT_CID = "repair_vis_r0"

def configs():
    return [{"cid": f"{m}_{t}_r{r}", "mode": m, "tests": t, "rounds": r} for m in MODES for t in TESTS for r in ROUNDS]

def default_message(task):
    return A.first_message(task, A.DEFAULT_INSTRUCTION)

# ---------------------------------------------------------------- self-generated tests
SELFTEST_INSTRUCTION = (
    "Read the following programming problem. Do not solve it. Instead, write up to 5 test cases as Python assert "
    "statements of the form `assert {entry}(...) == expected_value`. Each test must call `{entry}` with concrete "
    "arguments and check the exact return value that the problem statement requires. Cover typical inputs and edge "
    "cases, but only behaviour that the statement specifies unambiguously. Respond with the assert statements in a "
    "single ```python code block and nothing else.")

def selftest_message(task):
    return (SELFTEST_INSTRUCTION.format(entry=task["entry_point"]) + "\n\n```python\n" + task["prompt"].rstrip() + "\n```")

def parse_selftests(text, entry, max_tests=5):
    """Keep single-line asserts that call the entry point, parse as Python, and are distinct. Never checked against any
    reference solution (that would leak the hidden tests)."""
    code = A.extract_code(text)
    out = []
    for line in code.split("\n"):
        s = line.strip()
        if not s.startswith("assert ") or (entry + "(") not in s: continue
        s = s.split("  #")[0].rstrip()
        try:
            node = ast.parse(s)
        except SyntaxError:
            continue
        if len(node.body) != 1 or not isinstance(node.body[0], ast.Assert): continue
        if s not in [t["stmt"] for t in out]:
            out.append({"kind": "assert", "stmt": s})
        if len(out) >= max_tests: break
    return out

# ---------------------------------------------------------------- feedback messages
def _fmt(r):
    return f"- {r['test']}\n  -> {r['msg'] or 'failed'}"

def repair_message(vis_results, self_results=None, max_lines=6):
    """vis_results/self_results: evaluator result lists. All failing visible tests first, then failing self tests."""
    fv = [r for r in vis_results if not r["ok"]]
    fs = [r for r in (self_results or []) if not r["ok"]] if self_results is not None else []
    lines = []
    for r in fv[:max_lines]:
        lines.append(_fmt(r))
    for r in fs[:max(0, max_lines - len(lines))]:
        lines.append("[self-written] " + _fmt(r))
    if self_results is None:
        head = "Your code was run on the example tests from the problem statement and failed:\n"
        tail = ""
    else:
        head = ("Your code was run on the example tests from the problem statement and on tests you wrote yourself "
                "before solving the problem. These failed:\n")
        tail = ("\nTests marked [self-written] may themselves be wrong; if you are confident that such a test contradicts "
                "the problem statement, keep the behaviour the statement requires.")
    if not lines:
        lines = ["- the code did not run"]
    return (head + "\n".join(lines) + tail +
            "\nFix the function. Respond with the complete corrected function in a single ```python code block.")

# ---------------------------------------------------------------- scoring / selection inside a configuration
def score(vis_res, self_res, use_self):
    nv = sum(1 for r in vis_res["results"] if r["ok"]) if vis_res else 0
    ns = sum(1 for r in self_res["results"] if r["ok"]) if (use_self and self_res) else 0
    return (nv, ns)

def accepted(vis_res, self_res, use_self):
    return bool(vis_res["all_ok"]) and (bool(self_res["all_ok"]) if use_self else True)

# ---------------------------------------------------------------- rendering as free text (LM-prior pricing)
def config_as_text(cfg):
    t = A.DEFAULT_INSTRUCTION
    if cfg["rounds"] == 0:
        return t
    pre = ""
    if cfg["tests"] == "self":
        pre = ("Before you solve the problem you will be asked, in a separate request, to write up to 5 assert tests for "
               "the function from the problem statement alone. ")
        which = "on the example tests from the problem statement and on your own tests"
    else:
        which = "on the example tests from the problem statement"
    if cfg["mode"] == "repair":
        act = ("you will be shown the failing tests and asked to fix the code")
    else:
        act = ("a new independent answer to the original problem will be requested")
    n = cfg["rounds"]
    return (t + "\n\n" + pre + f"After you answer, your code will be run {which}. If any test fails, {act}, "
            f"for at most {n} extra attempt{'s' if n > 1 else ''}. The attempt that passes the most tests is kept.")

# ---------------------------------------------------------------- splits (outcome-blind)
def _h(s):
    return hashlib.sha256(s.encode()).hexdigest()

def assign_v3_splits(tasks):
    """Fresh (sealed) split: within each topic family, tasks sorted by sha256('v3fresh|'+task_id); positions with
    i mod 10 in {0, 3, 6} are FRESH (about 30%). The rest is the SEARCH split; inside it the v2 A/B holdout label is kept."""
    fam = {}
    for t in tasks: fam.setdefault(t["family_topic"], []).append(t)
    out = {}
    for f, ts in fam.items():
        ts = sorted(ts, key=lambda t: _h("v3fresh|" + t["task_id"]))
        for i, t in enumerate(ts):
            out[t["task_id"]] = "FRESH" if (i % 10) in (0, 3, 6) else "SEARCH"
    return out
