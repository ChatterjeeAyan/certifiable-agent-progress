"""Teacher-forced LM description length on GPU (HF transformers, bf16):
    b(text | context) = -log2 p_LM(text + <|im_end|> | system, user=context, assistant turn opened).

This is the GPU counterpart of coding_v3_replication/harness/lm_prior.py (llama.cpp, Q4_0 GGUF). Tokenization follows
that script exactly: the ChatML prefix and the continuation are tokenized separately (special tokens recognised),
and the end-of-turn token <|im_end|> is appended to the continuation, so the price includes stopping.

    python lm_score.py MODEL_DIR IN.jsonl OUT.jsonl [--label NAME]
IN rows : {"id", "condition", "context", "text"}      (context = the user message; text = the scaffold)
OUT rows: {"id", "condition", "model", "bits", "n_tokens", "n_context_tokens"}
Resumable: (id, condition, model) triples already in OUT are skipped.
"""
import argparse, json, math, os, sys, time

SYS = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def prefix_text(context):
    return f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{context}<|im_end|>\n<|im_start|>assistant\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--label", default=None, help="model name written to OUT (default: basename of model_dir)")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    label = a.label or os.path.basename(a.model_dir.rstrip("/"))
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                r = json.loads(l); done.add((r["id"], r["condition"], r["model"]))
            except Exception:
                pass
    rows = [json.loads(l) for l in open(a.inp)]
    rows = [r for r in rows if (r["id"], r["condition"], label) not in done]
    if not rows:
        print("nothing to do"); return
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    im_end = enc("<|im_end|>")
    assert len(im_end) == 1, im_end
    im_end = im_end[0]
    print(f"loaded {label} in {time.time()-t0:.0f}s; {len(rows)} items", flush=True)
    with open(a.out, "a") as f, torch.inference_mode():
        for r in rows:
            p = enc(prefix_text(r["context"]))
            c = enc(r["text"]) + [im_end]
            ids = torch.tensor([p + c], device="cuda")
            logits = model(ids).logits[0, len(p) - 1: len(p) - 1 + len(c)].float()
            lp = torch.log_softmax(logits, dim=-1).gather(1, torch.tensor(c, device="cuda")[:, None]).sum().item()
            f.write(json.dumps({"id": r["id"], "condition": r["condition"], "model": label, "bits": -lp / math.log(2),
                                "n_tokens": len(c), "n_context_tokens": len(p)}) + "\n")
            f.flush()
    print(f"done {label}: {len(rows)} items in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
