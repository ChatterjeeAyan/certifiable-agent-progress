"""v4: prompts, self-written tests, repair feedback, text renderings and the compute-matched control, for LiveCodeBench.

The structured knob space is the v3 space, imported unchanged from agent3.py (K = 16, uniform prior, b = 4 bits):
  mode in {repair, resample} x tests in {vis, self} x rounds in {0, 1, 2, 3}; default h0 = repair_vis_r0 (one call);
  acceptance, scoring (n visible tests passed, then n self tests passed) and the returned program are as in v3.
Only the task format changes: problems are LiveCodeBench problems (stdin programs or LeetCode-style `class Solution`
methods), "vis" tests are the problem's public example tests, and self-written tests are input/output pairs (stdin) or
`assert Solution().f(...) == v` statements (functional), parsed and never checked against a reference.
"""
import hashlib, json, re
import agent as A      # v2/v3 module: extract_code, code_key, clean_proposal, valid_proposal (unchanged)
import agent3 as G     # v3 knob space: configs, K, B_STRUCT, DEFAULT_CID, score, accepted, repair_message (unchanged)

configs, K, B_STRUCT, DEFAULT_CID = G.configs, G.K, G.B_STRUCT, G.DEFAULT_CID
score, accepted, repair_message = G.score, G.accepted, G.repair_message

DEFAULT_INSTRUCTION = ("Solve the following programming problem in Python 3. Respond with the complete solution in a "
                       "single ```python code block.")


def format_block(task):
    if task["kind"] == "functional":
        return ("### Format\nComplete the following starter code. Your solution is called as a method of class "
                "`Solution`.\n```python\n" + task["starter_code"].rstrip() + "\n```")
    return ("### Format\nYour program must read the input from standard input and write the answer to standard output.")


def first_message(task, instruction):
    return f"{instruction}\n\n### Problem\n{task['question'].strip()}\n\n{format_block(task)}"


def default_message(task):
    return first_message(task, DEFAULT_INSTRUCTION)


def final_program(task, code):
    return code


# ---------------------------------------------------------------- self-written tests
SELFTEST_STDIN = (
    "Read the following programming problem. Do not solve it. Instead, write up to 5 test cases for a program that "
    "solves it. Each test case is an input that satisfies the constraints and the exact output that the problem "
    "statement requires for it. Cover typical inputs and edge cases, but only behaviour that the statement specifies "
    "unambiguously, and keep every input small. Write each test case as two code blocks: first a block that starts with "
    "```input containing the exact standard input, then a block that starts with ```output containing the exact "
    "expected standard output. Respond with the test cases and nothing else.")
SELFTEST_FUNC = (
    "Read the following programming problem. Do not solve it. Instead, write up to 5 test cases as Python assert "
    "statements of the form `assert Solution().{entry}(...) == expected_value`. Each test must call `{entry}` with "
    "concrete arguments and check the exact return value that the problem statement requires. Cover typical inputs and "
    "edge cases, but only behaviour that the statement specifies unambiguously. Respond with the assert statements in a "
    "single ```python code block and nothing else.")


def selftest_message(task):
    if task["kind"] == "functional":
        return SELFTEST_FUNC.format(entry=task["func_name"]) + f"\n\n### Problem\n{task['question'].strip()}\n\n" + format_block(task)
    return SELFTEST_STDIN + f"\n\n### Problem\n{task['question'].strip()}"


_IO = re.compile(r"```input[ \t]*\n(.*?)```\s*```output[ \t]*\n(.*?)```", re.S)


def parse_selftests(text, task, max_tests=5):
    out = []
    if task["kind"] == "functional":
        import ast
        entry = f"Solution().{task['func_name']}("
        for line in A.extract_code(text).split("\n"):
            s = line.strip()
            if not s.startswith("assert ") or entry not in s: continue
            s = s.split("  #")[0].rstrip()
            try:
                node = ast.parse(s)
            except SyntaxError:
                continue
            if len(node.body) != 1 or not isinstance(node.body[0], ast.Assert): continue
            if s not in [t["stmt"] for t in out]: out.append({"kind": "assert", "stmt": s})
            if len(out) >= max_tests: break
        return out
    for inp, outp in _IO.findall(text or ""):
        if not inp.strip() or len(inp) > 2000 or len(outp) > 2000: continue
        t = {"kind": "io", "input": inp if inp.endswith("\n") else inp + "\n", "output": outp}
        if t not in out: out.append(t)
        if len(out) >= max_tests: break
    return out


def visible_tests(task):
    return [{"kind": "io", "input": t["input"], "output": t["output"]} for t in task["public_tests"]]


# ---------------------------------------------------------------- rendering as free text (LM-prior pricing)
def config_as_text(cfg):
    """v3 agent3.config_as_text with the v4 default instruction and 'test cases' for 'assert tests'."""
    t = DEFAULT_INSTRUCTION
    if cfg["rounds"] == 0:
        return t
    pre = ""
    if cfg["tests"] == "self":
        pre = ("Before you solve the problem you will be asked, in a separate request, to write up to 5 test cases for "
               "it from the problem statement alone. ")
        which = "on the example tests from the problem statement and on your own tests"
    else:
        which = "on the example tests from the problem statement"
    act = ("you will be shown the failing tests and asked to fix the code" if cfg["mode"] == "repair"
           else "a new independent answer to the original problem will be requested")
    n = cfg["rounds"]
    return (t + "\n\n" + pre + f"After you answer, your code will be run {which}. If any test fails, {act}, "
            f"for at most {n} extra attempt{'s' if n > 1 else ''}. The attempt that passes the most tests is kept.")


META_PROMPT = (
    "You are improving the instruction text (the 'scaffold') that is placed before every programming problem given to an "
    "AI coding assistant. Each problem is a competitive-programming problem from a recent contest. The solution is either "
    "a complete program that reads standard input and writes standard output, or a method of a class `Solution` with "
    "given starter code; the required format is stated after the problem. The assistant answers once, and the last "
    "```python code block in its answer is run against hidden tests that include large and edge-case inputs, with a time "
    "limit. The current default instruction is:\n\n"
    f"\"{DEFAULT_INSTRUCTION}\"\n\n"
    "Write one new instruction text that you expect to make the assistant pass more hidden tests. It must still ask for "
    "the complete solution in a single ```python code block. Use at most 120 words. Output only the instruction text, "
    "with no quotes and no commentary.")


def feedback_meta_prompt(history):
    lines = [META_PROMPT, "\nPreviously tried instruction texts and their pass rates on a development set of problems:"]
    for t, s in history:
        lines.append(f"\n[pass rate {s:.3f}]\n{t}")
    lines.append("\nWrite one new instruction text that you expect to beat all of these. Output only the instruction text.")
    return "\n".join(lines)


MENU_DESCRIBED = (
    "The instruction text may also announce an automatic testing procedure. It is chosen from a fixed menu by picking "
    "one value for each of three options:\n"
    "1. Number of extra attempts: 0, 1, 2 or 3. With 0 there is no testing procedure and the default instruction is "
    "used unchanged.\n"
    "2. What an extra attempt is: either the assistant is shown the failing tests and asked to fix its code (repair), "
    "or a new independent answer to the original problem is requested (resample).\n"
    "3. Which tests are run: the example tests from the problem statement, or those examples together with up to 5 "
    "test cases that the assistant writes from the problem statement alone, in a separate request before it solves "
    "the problem.\n"
    "If an extra attempt is used, the attempt that passes the most tests is kept. The instruction text should keep the "
    "default instruction and then describe the chosen procedure to the assistant.")


# ---------------------------------------------------------------- compute-matched control (pre-registered)
def max_calls(cfg):
    """Largest number of agent calls per task the configuration can make (the compute-matched k)."""
    return cfg["rounds"] + 1 + (1 if (cfg["tests"] == "self" and cfg["rounds"] > 0) else 0)


def mbr_exec(samples):
    """Execution-based majority vote over k default samples, using only the public test INPUTS (never the expected
    outputs). samples: list of (program, vis_record) in sampling order, where vis_record["results"][i]["got"] is the
    sample's output on public input i. Programs are grouped by their output signature; the largest group wins, ties go
    to the group that contains the earliest sample; the earliest program of the winning group is returned. A signature
    in which every output is an error or timeout loses to any signature with at least one real output.
    Returns the index of the chosen sample."""
    sig = []
    for prog, rec in samples:
        res = rec["results"] if rec else []
        sig.append(tuple(r.get("got", "") for r in res))
    def bad(s): return len(s) == 0 or all(str(x).startswith("<") for x in s)
    groups = {}
    for i, s in enumerate(sig): groups.setdefault(s, []).append(i)
    best = max(groups.items(), key=lambda kv: (not bad(kv[0]), len(kv[1]), -kv[1][0]))
    return best[1][0]


def _h(s):
    return hashlib.sha256(s.encode()).hexdigest()
