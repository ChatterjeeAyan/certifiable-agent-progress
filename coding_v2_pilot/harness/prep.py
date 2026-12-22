"""Build the task pool (outcome-blind): visible example tests, problem families, holdout split.
Writes data/tasks_raw.json (visible tests not yet validated). Run before ANY agent call.
Rules (pre-registered in prereg/preregistration.md):
  * pool = all HumanEval+ v0.1.10 (164) + MBPP+ v0.2.0 (378) tasks, minus HumanEval/32 whose canonical solution
    fails our evaluator (checked with canonical code only).
  * visible tests: MBPP+ -> the assert line(s) shown in the prompt; HumanEval+ -> doctest '>>>' pairs and
    single-line 'f(args) <sep> value' examples (sep in ==, ->, =>, ➞, 'should return', '# returns', 'returns',
    'is', '=') whose value parses as a Python literal. Kept only if the canonical solution passes them
    (parser sanity check, done by evaluator.py visible).
  * topic family = first matching keyword class (ordered list TOPICS) on the problem description, crossed with
    source; source x topic cells with < 8 tasks are merged into '<source>/misc'.
  * fine family = TF-IDF (unigram, sublinear tf, min df 2) + spherical k-means (k=48, 20 restarts, seed 0) on the
    description text, pooled over both sources.
  * holdout split: within each topic family, tasks sorted by sha256(task_id) and alternately assigned A/B.
"""
import ast, hashlib, json, re, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDE = {"HumanEval/32"}

TOPICS = [
 ('geometry', r'\b(area|perimeter|volume|surface|circle|triangle|rectangle|sphere|cylinder|cone|polygon|radius|angle|degrees?|radians?|cube|pyramid|rhombus|trapezium|hexagon|pentagon|coordinates?|distance)\b'),
 ('bits', r'\b(bits?|binary|xor|bitwise|toggle|set bits)\b'),
 ('string', r'\b(strings?|characters?|chars?|words?|vowels?|consonants?|substrings?|uppercase|lowercase|letters?|sentences?|text|alphabet\w*|spaces?|camel|snake|regex|brackets?|parenthes[ie]s)\b'),
 ('tuple', r'\b(tuples?)\b'),
 ('dict', r'\b(dictionar(y|ies)|dict|keys?)\b'),
 ('order', r'\b(sort\w*|maximum|minimum|max|min|largest|smallest|median|kth|biggest|greatest|ascending|descending)\b'),
 ('number', r'\b(primes?|digits?|factorials?|fibonacci|divisors?|divisible|gcd|lcm|integers?|numbers?|even|odd|sum|squares?|powers?|cubes?|decimal|nth|sequence)\b'),
 ('list', r'\b(lists?|arrays?|elements?|matrix|matrices|sublists?)\b'),
]
MIN_FAMILY = 8

def load():
    P = []
    for fn, src in [("HumanEvalPlus-v0.1.10.jsonl", "humaneval"), ("MbppPlus-v0.2.0.jsonl", "mbpp")]:
        for l in open(os.path.join(ROOT, "data", "evalplus_cache", fn)):
            t = json.loads(l); t["source"] = src
            if t["task_id"] not in EXCLUDE: P.append(t)
    return P

def description(t):
    pr = t["prompt"]
    if t["source"] == "mbpp":
        s = pr.strip().strip('"').strip()
        return " ".join(l.strip() for l in s.split("\n") if not l.strip().startswith("assert"))
    m = re.findall(r'("""|\'\'\')(.*?)\1', pr, re.S)
    d = m[-1][1] if m else pr
    return " ".join(l.strip() for l in d.split("\n") if not l.strip().startswith(">>>"))

def topic(text):
    t = text.lower()
    for name, rx in TOPICS:
        if re.search(rx, t): return name
    return "other"

def _balanced_call(s, entry):
    """return the call expression entry(...) at start of s if parentheses balance on this line."""
    if not s.startswith(entry + "("): return None, None
    depth = 0; instr = None
    for i, ch in enumerate(s):
        if instr:
            if ch == instr and s[i - 1] != "\\": instr = None
            continue
        if ch in "'\"": instr = ch; continue
        if ch in "([{": depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0: return s[:i + 1], s[i + 1:]
    return None, None

SEPS = [r"^==", r"^->", r"^=>", r"^➞", r"^#\s*returns?", r"^should return", r"^returns?", r"^is", r"^=", r"^→", r"^:"]

def _literal(v):
    v = v.strip().rstrip(".").strip()
    if not v: return None
    try:
        ast.literal_eval(v); return v
    except Exception:
        return None

def visible_tests(t):
    entry = t["entry_point"]; tests = []
    if t["source"] == "mbpp":
        for l in t["prompt"].split("\n"):
            if l.strip().startswith("assert"): tests.append({"kind": "assert", "stmt": l.strip()})
        return tests
    lines = t["prompt"].split("\n")
    for i, l in enumerate(lines):
        s = l.strip()
        if s.startswith(">>>"):
            call = s[3:].strip()
            if i + 1 < len(lines):
                exp = _literal(lines[i + 1].strip())
                if exp is not None and not lines[i + 1].strip().startswith(">>>"):
                    tests.append({"kind": "eq", "call": call, "expected": exp})
            continue
        call, rest = _balanced_call(s, entry)
        if call is None: continue
        rest = rest.strip()
        for sep in SEPS:
            m = re.match(sep, rest)
            if m:
                v = rest[m.end():].strip()
                if sep in (r"^->", r"^=>") and "=" in v and not v.startswith(("'", '"', "[", "(")):
                    v = v.split("=")[-1]
                exp = _literal(v)
                if exp is not None: tests.append({"kind": "eq", "call": call, "expected": exp})
                break
    # dedupe
    seen = set(); out = []
    for x in tests:
        k = json.dumps(x, sort_keys=True)
        if k not in seen: seen.add(k); out.append(x)
    return out

def tfidf_kmeans(texts, k=48, restarts=20, seed=0, iters=100):
    tok = [re.findall(r"[a-z]+", s.lower()) for s in texts]
    stop = set("a the of to and in is for an that be given by with as are on it from or this which at write function python return returns".split())
    tok = [[w for w in ws if w not in stop and len(w) > 1] for ws in tok]
    df = {}
    for ws in tok:
        for w in set(ws): df[w] = df.get(w, 0) + 1
    vocab = sorted(w for w, c in df.items() if c >= 2); idx = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(texts), len(vocab)))
    for r, ws in enumerate(tok):
        for w in ws:
            if w in idx: X[r, idx[w]] += 1
    X = np.where(X > 0, 1 + np.log(np.maximum(X, 1)), 0) * np.log((1 + len(texts)) / (1 + np.array([df[w] for w in vocab])))[None, :] + 0
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed); best = None
    for _ in range(restarts):
        C = X[rng.choice(len(X), k, replace=False)].copy()
        for _ in range(iters):
            lab = (X @ C.T).argmax(1)
            C2 = np.stack([X[lab == j].sum(0) if (lab == j).any() else C[j] for j in range(k)])
            C2 /= np.maximum(np.linalg.norm(C2, axis=1, keepdims=True), 1e-12)
            if np.allclose(C2, C): break
            C = C2
        obj = (X * C[lab]).sum()
        if best is None or obj > best[0]: best = (obj, lab.copy())
    return best[1]

def main():
    P = load()
    for t in P:
        t["description"] = description(t)
        t["topic"] = topic(t["description"])
        t["visible_tests_raw"] = visible_tests(t)
    from collections import Counter
    cnt = Counter((t["source"], t["topic"]) for t in P)
    for t in P:
        t["family_topic"] = f"{t['source']}/{t['topic']}" if cnt[(t['source'], t['topic'])] >= MIN_FAMILY else f"{t['source']}/misc"
    lab = tfidf_kmeans([t["description"] for t in P])
    for t, l in zip(P, lab): t["family_fine"] = f"k{int(l):02d}"
    # holdout split
    fam = {}
    for t in P: fam.setdefault(t["family_topic"], []).append(t)
    for f, ts in fam.items():
        ts.sort(key=lambda t: hashlib.sha256(t["task_id"].encode()).hexdigest())
        for i, t in enumerate(ts): t["split"] = "A" if i % 2 == 0 else "B"
    out = [{k: t[k] for k in ["task_id", "source", "entry_point", "prompt", "description", "topic", "family_topic", "family_fine", "split", "visible_tests_raw"]} for t in P]
    json.dump(out, open(os.path.join(ROOT, "data", "tasks_raw.json"), "w"), indent=1)
    print(len(out), "tasks;", len(set(t["family_topic"] for t in out)), "topic families;", len(set(t["family_fine"] for t in out)), "fine families")
    print(sorted(Counter(t["family_topic"] for t in out).items()))
    print("fine sizes", sorted(Counter(t["family_fine"] for t in out).values()))
    print("visible tests: tasks with >=1:", sum(bool(t["visible_tests_raw"]) for t in out), "HE with >=1:", sum(bool(t["visible_tests_raw"]) for t in out if t["source"] == "humaneval"))

if __name__ == "__main__":
    main()
