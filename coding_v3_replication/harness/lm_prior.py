"""LLM-likelihood prior over free-text scaffolds: b(h) = -log2 p_LM(text(h) + <|im_end|> | fixed meta-prompt).
Local open-weight model on CPU (llama.cpp, Qwen2.5-Instruct GGUF). Exact teacher-forced log-probabilities.
  python harness/lm_prior.py GGUF IN.jsonl OUT.jsonl      (IN rows: {"id", "text"}; meta-prompt = agent.META_PROMPT)
The conditioning context is fixed BEFORE any outcome is observed (pre-registered), so the prior is data-independent
even though round-2 proposals were generated with feedback.
"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A

SYS = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

def main(gguf, inp, outp, threads=16):
    from llama_cpp import Llama
    llm = Llama(model_path=gguf, n_ctx=8192, n_threads=threads, n_batch=512, logits_all=True, verbose=False)
    tok = lambda s: llm.tokenize(s.encode("utf-8"), add_bos=False, special=True)
    im_end = tok("<|im_end|>")[0]
    prefix = tok(f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{A.META_PROMPT}<|im_end|>\n<|im_start|>assistant\n")
    done = set()
    if os.path.exists(outp):
        done = {json.loads(l)["id"] for l in open(outp)}
    with open(outp, "a") as f:
        for l in open(inp):
            r = json.loads(l)
            if r["id"] in done: continue
            cont = tok(r["text"]) + [im_end]
            llm.reset(); llm.eval(prefix + cont)
            sc = np.asarray(llm.scores, dtype=np.float64)
            lp = 0.0
            for i, t in enumerate(cont):
                row = sc[len(prefix) - 1 + i]; m = row.max()
                lp += row[t] - (m + math.log(np.exp(row - m).sum()))
            f.write(json.dumps({"id": r["id"], "bits": -lp / math.log(2), "n_tokens": len(cont), "gguf": os.path.basename(gguf)}) + "\n"); f.flush()

if __name__ == "__main__":
    main(*sys.argv[1:4])
