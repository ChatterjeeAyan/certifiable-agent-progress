"""Study R6 menu: 16 completion scaffolds = 4 binary knobs; default c00 = all off. Uniform prior, b = 4 bits.
bit 0 (1) CROSS : cross-file snippet budget 512 tokens | 2048 tokens
bit 1 (2) FILE  : in-file budget 1536 tokens | 6144 tokens (imports + the code before the cursor)
bit 2 (4) UNUSED: snippets ranked by BM25 | snippets whose identifier is not yet used before the cursor first, then BM25
bit 3 (8) DRAFT : BM25 query = last 10 lines | RepoCoder-style second pass: last 10 lines + the line drafted by the same
                  scaffold without this knob, then regenerate
The default is a BM25 retrieval-augmented prompt of 2048 tokens, modelled on CrossCodeEval's. Snippets are the ones that
RepoBench ships with the task (definitions reachable from the file's imports); the gold snippet index is never read."""
import math, re
from collections import Counter
CONFIGS = [dict(cid=f"c{i:02d}", cross=2048 if i & 1 else 512, infile=6144 if i & 2 else 1536, unused=bool(i & 4), draft=bool(i & 8)) for i in range(16)]
BASE = [c for c in CONFIGS if not c["draft"]]; DRAFT = [c for c in CONFIGS if c["draft"]]
BY = {c["cid"]: c for c in CONFIGS}
def parent(cid): return f"c{int(cid[1:]) - 8:02d}"
WORD = re.compile(r"[A-Za-z]+|\d+")
def toks(s): return [w.lower() for w in WORD.findall(re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s))]
def bm25(query, docs, k1=1.5, b=0.75):
    D = [Counter(toks(x)) for x in docs]; L = [sum(c.values()) for c in D]; avg = max(sum(L) / max(len(L), 1), 1e-9); n = len(D)
    df = Counter(w for c in D for w in c); q = set(toks(query)); S = []
    for c, l in zip(D, L):
        S.append(sum(math.log(1 + (n - df[w] + .5) / (df[w] + .5)) * c[w] * (k1 + 1) / (c[w] + k1 * (1 - b + b * l / avg)) for w in q if w in c))
    return S
def rank(task, cfg, draft=None):
    q = "\n".join(task["code"].rstrip("\n").split("\n")[-10:]) + ("\n" + draft if draft else "")
    ctx = task["context"]; S = bm25(q, [c["path"] + "\n" + c["snippet"] for c in ctx])
    def used(c): return re.search(r"\b" + re.escape(c["identifier"]) + r"\b", task["code"]) is not None
    return sorted(range(len(ctx)), key=lambda i: ((used(ctx[i]) if cfg["unused"] else False), -S[i], i))
def head(tok, s, n):
    ids = tok.encode(s[: n * 12], add_special_tokens=False); return s if len(ids) <= n and len(s) <= n * 12 else tok.decode(ids[:n])
def tail(tok, s, n):
    t = s[-n * 12:]; ids = tok.encode(t, add_special_tokens=False); return t if len(ids) <= n else tok.decode(ids[-n:])
def nt(tok, s): return len(tok.encode(s, add_special_tokens=False))
def end(tok):
    """Final newline only if the tokenizer keeps it apart from the next line's indentation. StarCoder2's merges them, and a bare newline then makes it start a new file."""
    a, b = (tok.encode(s, add_special_tokens=False) for s in ("x = 1\n", "x = 1\n        y = 2")); return "\n" if b[: len(a)] == a else ""
def build(tok, task, cfg, draft=None):
    left, parts = cfg["cross"], []
    for i in rank(task, cfg, draft):
        if left < 16: break
        c = task["context"][i]; s = head(tok, f"# Path: {c['path']}\n{c['snippet'].rstrip()}\n", left); parts.append(s.rstrip() + "\n"); left -= nt(tok, s)
    imp = head(tok, task["imports"].rstrip() + "\n", cfg["infile"] // 2); code = tail(tok, task["code"].rstrip("\n") + "\n", cfg["infile"] - nt(tok, imp))
    return f"# Repo Name: {task['repo'].split('/')[-1]}\n" + "\n".join(parts) + f"\n# Path: {task['file_path']}\n{imp.rstrip()}\n{code.rstrip(chr(10))}" + end(tok)
def first_line(text):
    for l in text.split("\n"):
        if l.strip() and not l.strip().startswith("#"): return l.strip()
    return ""
def success(text, task): return int(first_line(text) == task["next_line"].strip())
