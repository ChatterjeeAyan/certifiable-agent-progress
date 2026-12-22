"""Task-level recount with a sign-type test that is valid under arbitrary task heterogeneity (added 14 Dec 2026).

Under Model C conditional on the environments, tasks are independent but not identically distributed. For such tasks
the e-value W(n10, n01) = int_0^1 (1+lam)^n10 (1-lam)^n01 dlam has expectation at most 1 under Delta_task <= 0
(each factor has mean 1 + lam (p_i - q_i)), so certifying iff W >= 2^b / delta is valid at level delta 2^-b for any
heterogeneity (appendix, Prop. t1-weak). Closed form (Beta-binomial identity, k = n10 + n01):
    W = 2 P(Bin(k+1, 1/2) <= n10) / ((k+1) P(Bin(k, 1/2) = n10)).
Compared with the exact sign test it costs at most log2(k+1) bits. Evidence in bits: log2 W.

Run from swebench_audit/data:  python ../robustness/mixture_sign_counts.py
Output: ../results/robustness/mixture_sign_counts.csv
"""
import numpy as np, pandas as pd
from scipy import stats

DELTA = 0.05
BITS = [0, 8, 16, 32, 64]


def log2_W(n10, n01):
    n10 = np.asarray(n10, float); n01 = np.asarray(n01, float); k = n10 + n01
    num = np.log(2) + stats.binom.logcdf(n10, k + 1, 0.5)
    den = np.log(k + 1) + stats.binom.logpmf(n10, k, 0.5)
    return (num - den) / np.log(2)


def sign_bits(n10, n01):
    n10 = np.asarray(n10); return -stats.binom.logsf(n10 - 1, n10 + np.asarray(n01), 0.5) / np.log(2)


def main():
    J = pd.read_csv("../results/cert_sota_jumps.csv"); J = J[(J.bits == 0) & (J.board == "all")]
    P = pd.read_csv("../results/cert_pairs_same_model.csv"); P = P[P.bits == 0] if "bits" in P else P
    rows = []
    for label, df in [(f"jumps:{s}", g) for s, g in J.groupby("split")] + [(f"same_model:{s}", g) for s, g in P.groupby("split")]:
        w = log2_W(df.n10.values, df.n01.values); s = sign_bits(df.n10.values, df.n01.values)
        for b in BITS:
            need = b + np.log2(1 / DELTA)
            rows.append(dict(set=label, bits=b, n=len(df), mixture_sign=int((w >= need).sum()), sign=int((s >= need).sum()),
                             median_gap_bits=float(np.median(s - w))))
    out = pd.DataFrame(rows)
    out.to_csv("../results/robustness/mixture_sign_counts.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
