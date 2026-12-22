"""Design calculation for R6 (pilot data only). Resamples pilot repositories to n = 240 and applies the registered rule.
python power6.py pilot_AGENT.jsonl ..."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certs6 as C
rng = np.random.default_rng(6)
for fn in sys.argv[1:]:
    R = [json.loads(l) for l in open(fn)]; c, e, D, S, T = C.matrix(R, "pilot")
    b = np.mean(list(S["c00"].values())); print(fn, "envs", len(e), "tasks", len(T), "c00 %.3f" % b, "max prompt", max(r["prompt_tokens"] for r in R))
    print("  gain (points):", {x: round(100 * g, 1) for x, g in zip(c, D.mean(1))}); print("  sd of D_j:", {x: round(g, 2) for x, g in zip(c, D.std(1))})
    for n in (240,):
        ok = []
        for _ in range(40):
            ix = rng.integers(0, len(e), n); k = int(np.argmax(D[:, ix].mean(1))); ok.append((C.L_bet(D[k, ix], 4, 20) > 0, C.L_t(D[k, ix], 4) > 0, C.prod_bits(D[k, ix]) >= 8.32))
        print("  n", n, "certified bet/t/product (optimistic, resampled pilot):", np.mean(ok, 0))
