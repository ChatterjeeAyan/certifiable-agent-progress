"""Coding-agent scaffolds for HumanEval+/MBPP+: prompt construction, code extraction, repair messages.
The structured knob space (pre-registered, prereg/preregistration.md):
  reason  in {0,1}  : brief step-by-step reasoning about algorithm and edge cases before the code (same call)
  shots   in {0,2}  : two worked examples (hand-written problems disjoint from both benchmarks)
  repair  in {0,1,2}: rounds of repair driven ONLY by the visible example tests shown in the problem statement
K = 12 configurations, uniform structured prior pi(h) = 1/12 (log2 12 = 3.585 bits).
Default scaffold = (reason=0, shots=0, repair=0).
Free-text scaffolds replace the instruction text and run with the default mechanics (one call, no repair).
"""
import re, json, hashlib

DEFAULT_INSTRUCTION = ("Complete the following Python function. Respond with the complete function implementation "
                       "(including any imports it needs) in a single ```python code block.")
REASON_INSTRUCTION = ("Before writing the code, briefly reason step by step about the algorithm and the edge cases "
                      "(one short paragraph), then give the code block.")

SHOTS = [
    {"problem": 'def run_length_encode(s: str) -> list:\n    """Return the run-length encoding of s as a list of (character, count) tuples.\n    >>> run_length_encode("aaabcc")\n    [(\'a\', 3), (\'b\', 1), (\'c\', 2)]\n    """\n',
     "reasoning": "Scan the string once, keeping the current character and its count; when the character changes, emit the finished run. The empty string has no runs, so return an empty list.",
     "code": 'def run_length_encode(s: str) -> list:\n    runs = []\n    for ch in s:\n        if runs and runs[-1][0] == ch:\n            runs[-1] = (ch, runs[-1][1] + 1)\n        else:\n            runs.append((ch, 1))\n    return runs\n'},
    {"problem": '"""\nWrite a function to return the second largest distinct value in a list of numbers, or None if it does not exist.\nassert second_largest([4, 1, 4, 3]) == 3\n"""\n',
     "reasoning": "Duplicates must not count twice, so work with the set of distinct values. If fewer than two distinct values exist, return None; otherwise remove the maximum and return the maximum of the rest.",
     "code": 'def second_largest(nums):\n    vals = set(nums)\n    if len(vals) < 2:\n        return None\n    vals.remove(max(vals))\n    return max(vals)\n'},
]

def configs():
    out = []
    for reason in (0, 1):
        for shots in (0, 2):
            for repair in (0, 1, 2):
                out.append({"cid": f"s_r{reason}_e{shots}_f{repair}", "reason": reason, "shots": shots, "repair": repair})
    return out

DEFAULT_CID = "s_r0_e0_f0"

def instruction_text(reason):
    return DEFAULT_INSTRUCTION + ((" " + REASON_INSTRUCTION) if reason else "")

def shots_block(reason, shots):
    if not shots: return ""
    parts = ["Here are two solved examples.\n"]
    for i, s in enumerate(SHOTS[:shots]):
        ans = (s["reasoning"] + "\n\n" if reason else "") + "```python\n" + s["code"] + "```"
        parts.append(f"Example {i+1}:\n```python\n{s['problem']}```\nAnswer:\n{ans}\n")
    return "\n".join(parts) + "\nNow solve the following problem.\n"

def first_message(task, instruction, shots_txt=""):
    return f"{instruction}\n\n{shots_txt}\n```python\n{task['prompt'].rstrip()}\n```".replace("\n\n\n", "\n\n")

def structured_first_message(task, cfg):
    return first_message(task, instruction_text(cfg["reason"]), shots_block(cfg["reason"], cfg["shots"]))

def repair_message(vis_results):
    fails = [r for r in vis_results if not r["ok"]][:4]
    lines = []
    for r in fails:
        lines.append(f"- {r['test']}\n  -> {r['msg'] or 'failed'}")
    return ("Your code was run on the example tests from the problem statement and failed:\n" + "\n".join(lines) +
            "\nFix the function. Respond with the complete corrected function in a single ```python code block.")

FENCE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)

def extract_code(text):
    blocks = FENCE.findall(text or "")
    if blocks:
        # prefer the last block that defines a function; else the last block
        for b in reversed(blocks):
            if re.search(r"^\s*def ", b, re.M): return b
        return blocks[-1]
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)$", text or "", re.S)  # unterminated fence
    if m: return m.group(1)
    return text or ""

def final_program(task, code):
    """HumanEval: prepend the prompt (imports + helper functions; the docstring-only stub is overridden by the
    model's definition). MBPP: the prompt is only a docstring, so use the code as is."""
    if task["source"] == "humaneval":
        return task["prompt"].rstrip() + "\n    pass\n\n" + code
    return code

def code_key(task_id, program):
    return hashlib.sha256((task_id + "\x00" + program).encode()).hexdigest()[:24]

# ---------- free-text scaffold search ----------
META_PROMPT = (
    "You are improving the instruction text (the 'scaffold') that is placed before every programming problem given to an "
    "AI coding assistant. Each problem is a Python function signature with a docstring, or a short task description with "
    "one example assert. The assistant answers once, and the last ```python code block in its answer is executed against "
    "hidden unit tests that include many edge cases. The current default instruction is:\n\n"
    f"\"{DEFAULT_INSTRUCTION}\"\n\n"
    "Write one new instruction text that you expect to make the assistant pass more hidden tests. It must still ask for "
    "the complete function in a single ```python code block. Use at most 120 words. Output only the instruction text, "
    "with no quotes and no commentary.")

def feedback_meta_prompt(history):
    """history: list of (text, passrate_on_split_A_tasks). Used only to generate round-2 proposals."""
    lines = [META_PROMPT, "\nPreviously tried instruction texts and their pass rates on a development set of problems:"]
    for t, s in history:
        lines.append(f"\n[pass rate {s:.3f}]\n{t}")
    lines.append("\nWrite one new instruction text that you expect to beat all of these. Output only the instruction text.")
    return "\n".join(lines)

def clean_proposal(text):
    t = (text or "").strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'": t = t[1:-1].strip()
    return t

def valid_proposal(t):
    return 20 <= len(t) <= 1200

def structured_config_as_text(cfg):
    """Rendering of a structured configuration as a free-text scaffold (for pricing it under the LM prior)."""
    t = instruction_text(cfg["reason"])
    if cfg["shots"]:
        t += "\n\n" + shots_block(cfg["reason"], cfg["shots"]).strip()
    if cfg["repair"]:
        t += (f"\n\nAfter you answer, your code will be run on the example tests from the problem statement; if any fail "
              f"you will be shown the failures and asked to fix the code (at most {cfg['repair']} round"
              f"{'s' if cfg['repair'] > 1 else ''}).")
    return t
