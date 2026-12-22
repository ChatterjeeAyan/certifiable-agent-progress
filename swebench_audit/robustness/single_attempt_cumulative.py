"""Cumulative SWE-bench Verified rise: all submissions vs single-attempt only; discordant-pair bound and clean-win evidence.
python robustness/single_attempt_cumulative.py [SWEBENCH_AUDIT_DIR]   (default: the current directory, run from swebench_audit/)
Output used in the paper: results/robustness/single_attempt_cumulative.txt."""
import sys, math
import numpy as np, pandas as pd
from scipy import stats
d = sys.argv[1] if len(sys.argv) > 1 else "."
S = pd.read_csv(f"{d}/data/swebench_submissions.csv"); S = S[(S.split == "verified") & (S.status == "ok")]
T = pd.read_parquet(f"{d}/data/swebench_tidy.parquet"); T = T[T.split == "verified"]
Y = T.pivot_table(index="submission", columns="instance_id", values="resolved", aggfunc="max").astype(float)
print("subs ok", len(S), "attempts values", S.attempts.astype(str).value_counts().to_dict())
cpl = lambda k, n, a: 0.0 if k <= 0 else float(stats.beta.ppf(a, k, n - k + 1))
cpu = lambda k, n, a: 1.0 if k >= n else float(stats.beta.isf(a, k + 1, n - k))
def records(sub):
    sub = sub.sort_values(["date", "submission"]); best = -1; R = []
    for x in sub.itertuples():
        r = Y.loc[x.submission].sum()
        if r > best: best = r; R.append(x.submission)
    return R
def report(tag, sub):
    R = records(sub); a, b = Y.loc[R[-1]].values, Y.loc[R[0]].values; N = len(a)
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum()); K = len(sub)
    print(f"\n{tag}: {K} submissions, {len(R)} records ({len(R)-1} steps); first {R[0]} {b.mean():.3f} -> last {R[-1]} {a.mean():.3f}; n10={n10} n01={n01}")
    for bits in (math.log2(K * (K - 1)), 15.0, 64, 100):
        al = 0.05 * 2 ** -bits / 2; print(f"  b={bits:5.1f}: discordant-pair L = {100*(cpl(n10, N, al) - cpu(n01, N, al)):.1f} points")
    lo, hi = 0, 2000
    for _ in range(60):
        m = (lo + hi) / 2; al = 0.05 * 2 ** -m / 2
        lo, hi = (m, hi) if cpl(n10, N, al) - cpu(n01, N, al) > 0 else (lo, m)
    print(f"  size bound positive up to {lo:.1f} bits; clean-win evidence {n10 if n01 == 0 else 'n/a (losses)'} bits -> sign certified up to {n10 - math.log2(20):.1f} bits" if n01 == 0 else f"  size bound positive up to {lo:.1f} bits")
report("all", S)
report("single-attempt", S[S.attempts.astype(str) == "1"])
