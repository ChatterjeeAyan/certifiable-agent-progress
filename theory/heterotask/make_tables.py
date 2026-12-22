"""Collect result lines into markdown tables (dedup by (N, alpha), last wins)."""
import re
rows = {}
for line in open('t1_exhaustive.out'):
    if not line.startswith('N='): continue
    m = re.match(r"N=(\d+) alpha=(\S+) tuples=(\d+) refined=(\d+) alpha\*=(\S+) \(k\*=(\d+)\) grid_max=(\S+) refined_max=(\S+) at (\(.*?\)|None)", line)
    if m: rows[(int(m[1]), float(m[2]))] = m
out = ["| $N$ | $\\alpha$ | tuples searched | tuples refined | $\\alpha^*_N$ ($k^*$) | max found | exceeds $\\alpha^*_N$? |", "|---|---|---|---|---|---|---|"]
for (N, a), m in sorted(rows.items()):
    ex = float(m[8]) > float(m[5]) * (1 + 1e-9)
    out.append(f"| {N} | {a:.4g} | {m[3]} | {m[4]} | {float(m[5]):.6g} ({m[6]}) | {float(m[8]):.6g} | {'YES' if ex else 'no'} |")
print("\n".join(out))
print()
out = ["| $N$ | $\\alpha$ | $\\alpha^*_N$ ($k^*$) | strata search max / $\\alpha^*_N$ | structured families max / $\\alpha^*_N$ |", "|---|---|---|---|---|"]
try:
    for line in open('t1_strata.out'):
        m = re.match(r"N=(\d+) alpha=(\S+) alpha\*=(\S+) \(k\*=(\d+)\) strata-search max=(\S+) \((\S+) alpha\*\) structured max=(\S+) \((\S+) alpha\*\)", line)
        if m: out.append(f"| {m[1]} | {float(m[2]):.4g} | {float(m[3]):.6g} ({m[4]}) | {m[6]} | {m[8]} |")
except FileNotFoundError: pass
print("\n".join(out))
