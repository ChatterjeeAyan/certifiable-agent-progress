"""Study A5: outcome-blind LM text prices of the 16 configurations.
b_text(h) = -log2 P_M(serialize(h) + <|im_end|> | META_PROMPT_A5) under the scoring model served at --url
(primary: Qwen2.5-7B-Instruct bf16). Writes data/lm_bits_a5.jsonl.
"""
import argparse, json, math, os, sys, requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import menu5 as M

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tokenize(url, model, text):
    r = requests.post(url + "/tokenize", json=dict(model=model, prompt=text, add_special_tokens=False), timeout=120)
    r.raise_for_status()
    return r.json()["tokens"]


def price(url, model, cfg):
    pre = M.meta_prefix()
    full = pre + M.serialize(cfg) + "<|im_end|>"
    n_pre = len(tokenize(url, model, pre))
    toks = tokenize(url, model, full)
    assert toks[:n_pre] == tokenize(url, model, pre), "prefix tokenization not stable"
    r = requests.post(url + "/v1/completions", json=dict(model=model, prompt=toks, max_tokens=1, temperature=0.0,
                                                          prompt_logprobs=0), timeout=300)
    r.raise_for_status()
    pl = r.json()["choices"][0]["prompt_logprobs"]
    nats = 0.0
    for i in range(n_pre, len(toks)):
        d = pl[i]
        nats += d[str(toks[i])]["logprob"]
    return -nats / math.log(2), len(toks) - n_pre


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000"); p.add_argument("--model", default="agent")
    p.add_argument("--scorer", default="Qwen2.5-7B-Instruct")
    a = p.parse_args()
    out = os.path.join(HERE, "data", "lm_bits_a5.jsonl")
    with open(out, "w") as f:
        for c in M.CONFIGS:
            bits, n = price(a.url.rstrip("/"), a.model, c)
            rec = dict(config=c["cid"], bits=bits, n_tokens=n, scorer=a.scorer, text=M.serialize(c))
            f.write(json.dumps(rec) + "\n")
            print(c["cid"], f"{bits:.1f} bits, {n} tokens", flush=True)
