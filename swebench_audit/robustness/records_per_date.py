"""Record definition check (added 16 Dec 2026): one record per submission date.

The record list orders submissions by (date, directory name), so several submissions with the same date can form
consecutive "records" ordered alphabetically (three Verified records are dated 2024-04-02). Here the best submission of
each date stands for that date. For each record jump we report the exact sign-test evidence in bits, the McNemar gain
criterion (sign test at level alpha/2, one more bit) and the mixture e-value of Prop. heterotask (ii).

Run from swebench_audit/:  python robustness/records_per_date.py
Output: results/robustness/records_per_date.csv, records_per_date_summary.md
"""
import math, os
import numpy as np, pandas as pd
from scipy import stats, integrate

DELTA = 0.05


def records(rate, collapse):
    S = sorted(rate.index, key=lambda s: (s[:8], s))
    if collapse:
        best = {}
        for s in S:
            if s[:8] not in best or rate[s] > rate[best[s[:8]]]:
                best[s[:8]] = s
        S = [best[d] for d in sorted(best)]
    rec, m = [], -1.0
    for s in S:
        if rate[s] > m + 1e-12:
            rec.append(s); m = rate[s]
    return rec


def main():
    T = pd.read_parquet("data/swebench_tidy.parquet")
    T = T[T.split == "verified"]
    Y = T.pivot_table(index="instance_id", columns="submission", values="resolved", aggfunc="first").astype(float)
    rate = Y.mean()
    rows, summ = [], []
    for collapse in (False, True):
        r = records(rate, collapse)
        for a, b in zip(r[1:], r[:-1]):
            n10 = int(((Y[a] == 1) & (Y[b] == 0)).sum()); n01 = int(((Y[a] == 0) & (Y[b] == 1)).sum())
            ev = -math.log2(stats.binom.sf(n10 - 1, n10 + n01, 0.5))
            W = math.log2(integrate.quad(lambda l: (1 + l) ** n10 * (1 - l) ** n01, 0, 1, limit=200)[0])
            rows.append(dict(one_per_date=collapse, prev=b, new=a, new_date=a[:8], prev_rate=rate[b], new_rate=rate[a],
                             n10=n10, n01=n01, sign_bits=ev, mixture_bits=W))
        D = pd.DataFrame([x for x in rows if x["one_per_date"] == collapse])
        for bb in (0, 8, 16):
            need = bb + math.log2(1 / DELTA)
            summ.append(dict(one_per_date=collapse, jumps=len(D), bits=bb, sign=int((D.sign_bits >= need).sum()),
                             mcnemar=int((D.sign_bits >= need + 1).sum()), mixture=int((D.mixture_bits >= need).sum()),
                             max_sign_bits_after_2024_05=round(D[D.new_date > "20240531"].sign_bits.max(), 2)))
    out = "results/robustness"
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{out}/records_per_date.csv", index=False)
    S = pd.DataFrame(summ)
    with open(f"{out}/records_per_date_summary.md", "w") as f:
        f.write("# Verified record jumps: as listed vs one record per date\n\n" + S.to_string(index=False) + "\n")
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
