"""G1: build the items to price (outcome-blind; frozen in prereg_g1.md before any scoring).

Texts (from the v3 replication, unchanged):
  * the 16 structured configurations rendered as text by coding_v3_replication/harness/agent3.config_as_text
    (ids "struct|<cid>", as in coding_v3_replication/data/lm_bits_7b.jsonl);
  * the 24 hosted free-text proposals of v3 (ids "<run>|<hid>", as in lm_bits_7b.jsonl).
Conditions (the user message that precedes the scaffold text; the system prompt is Qwen's default):
  * "uncond"      : the v2/v3 META_PROMPT alone, exactly as priced in the paper;
  * "menu"        : META_PROMPT followed by MENU_DESCRIBED, a description in words of the three knobs and their values
                    (PRIMARY menu condition; it does not contain the rendered texts);
  * "menu_verbatim": META_PROMPT followed by the list of the 13 distinct rendered texts and an instruction to output one
                    of them exactly (an upper-bound condition: the best a prior that knows the menu verbatim can do).
    python harness/make_items_g1.py  ->  data/items_g1.jsonl
"""
import json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V3 = os.path.join(os.path.dirname(ROOT), "coding_v3_replication")
sys.path.insert(0, os.path.join(V3, "harness"))
import agent as A    # v2/v3 module: META_PROMPT, DEFAULT_INSTRUCTION
import agent3 as G   # v3 knob space and config_as_text

MENU_DESCRIBED = (
    "The instruction text may also announce an automatic testing procedure. It is chosen from a fixed menu by picking "
    "one value for each of three options:\n"
    "1. Number of extra attempts: 0, 1, 2 or 3. With 0 there is no testing procedure and the default instruction is "
    "used unchanged.\n"
    "2. What an extra attempt is: either the assistant is shown the failing tests and asked to fix its code (repair), "
    "or a new independent answer to the original problem is requested (resample).\n"
    "3. Which tests are run: the example tests from the problem statement, or those examples together with up to 5 "
    "assert tests that the assistant writes from the problem statement alone, in a separate request before it solves "
    "the problem.\n"
    "If an extra attempt is used, the attempt that passes the most tests is kept. The instruction text should keep the "
    "default instruction and then describe the chosen procedure to the assistant.")


def menu_verbatim_block():
    seen, opts = set(), []
    for c in G.configs():
        t = G.config_as_text(c)
        if t not in seen:
            seen.add(t); opts.append(t)
    lines = ["The instruction text must be one of the following options, copied exactly. Output only the chosen "
             "option's text."]
    for i, t in enumerate(opts, 1):
        lines.append(f"\nOption {i}:\n{t}")
    return "\n".join(lines), len(opts)


def contexts():
    mv, n_opts = menu_verbatim_block()
    return {"uncond": A.META_PROMPT,
            "menu": A.META_PROMPT + "\n\n" + MENU_DESCRIBED,
            "menu_verbatim": A.META_PROMPT + "\n\n" + mv}, n_opts


def texts():
    out = [{"id": f"struct|{c['cid']}", "kind": "structured", "cid": c["cid"], "text": G.config_as_text(c)} for c in G.configs()]
    for l in open(os.path.join(V3, "results", "freetext_scaffolds_v3.jsonl")):
        s = json.loads(l)
        run = s["model"].split(":")[-1].replace(".gguf", "") + f"_s{s['seed']}"
        out.append({"id": f"{run}|{s['hid']}", "kind": "freetext", "cid": s["hid"], "text": s["text"]})
    return out


def main():
    ctx, n_opts = contexts()
    items = [dict(t, condition=k, context=v) for k, v in ctx.items() for t in texts()]
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    p = os.path.join(ROOT, "data", "items_g1.jsonl")
    with open(p, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    with open(os.path.join(ROOT, "data", "contexts_g1.json"), "w") as f:
        json.dump(ctx, f, indent=1)
    print(len(items), "items;", n_opts, "distinct structured texts;",
          {k: hashlib.sha256(v.encode()).hexdigest()[:12] for k, v in ctx.items()})


if __name__ == "__main__":
    main()
