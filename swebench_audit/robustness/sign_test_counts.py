"""Exploratory robustness check (added 8 Dec 2026, after the main retrospective analysis).

The retrospective counts in the paper use the exact discordant-pair bound (Clopper-Pearson on n10 and n01) and the
betting bound. To certify only the SIGN of a task-level gain, the exact one-sided sign test (McNemar) is more powerful:
conditional on the n_d = n10 + n01 discordant tasks, n10 ~ Bin(n_d, theta) with theta = p10 / (p10 + p01) <= 1/2 under
"gain <= 0" (Model T, i.i.d. tasks). A comparison charged b bits is certified iff its p-value is at most delta 2^-b, i.e.

    evidence bits  e = -log2 P(Bin(n_d, 1/2) >= n10)   >=   b + log2(1/delta).

The magnitude bound used in the coding studies (mcnemar_gain_lower) splits the level and needs e >= b + log2(2/delta).
This script recounts certifiable state-of-the-art jumps, same-model pairs and adjacent mini-SWE-agent pairs with the
sign test, and recomputes the greedy certified chain and the look-back with it. It changes no existing output.

Run from swebench_audit/data:  python ../robustness/sign_test_counts.py
Outputs (in swebench_audit/results/robustness/): sign_test_counts.csv, sign_test_chain.csv, sign_test_summary.md
"""
import os
import numpy as np, pandas as pd
from scipy import stats

DELTA = 0.05
BITS = [0, 8, 16, 32, 64]
RES = "../results"
OUT = "../results/robustness"


def md(df):
    """Markdown table without the optional tabulate dependency."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def evidence_bits(n10, n01):
    n10 = np.asarray(n10); nd = n10 + np.asarray(n01)
    return -stats.binom.logsf(n10 - 1, nd, 0.5) / np.log(2)


def counts(df, label):
    rows = []
    e = evidence_bits(df.n10.values, df.n01.values)
    for b in BITS:
        rows.append(dict(set=label, bits=b, n=len(df),
                         sign=int((e >= b + np.log2(1 / DELTA) - 1e-12).sum()),
                         mcnemar_mag=int((e >= b + np.log2(2 / DELTA) - 1e-12).sum()),
                         cp_disc=int((df[df.bits == b].lb_cp_disc > 0).sum()) if "lb_cp_disc" in df else None))
    return rows


J = pd.read_csv(f"{RES}/cert_sota_jumps.csv")
P = pd.read_csv(f"{RES}/cert_pairs_same_model.csv")
A = pd.read_csv(f"{RES}/cert_pairs_mini_adjacent.csv")
rows = []
for (sp, board), g in J.groupby(["split", "board"]):
    g0 = g[g.bits == 0]
    r = counts(g0, f"sota_jumps:{sp}:{board}")
    for x in r:  # cp_disc count at each budget from the stored rows
        x["cp_disc"] = int((g[g.bits == x["bits"]].lb_cp_disc > 0).sum())
    rows += r
for sp, g in P.groupby("split"):
    g0 = g[g.bits == 0]
    r = counts(g0, f"same_model_pairs:{sp}")
    for x in r:
        x["cp_disc"] = int((g[g.bits == x["bits"]].lb_cp_disc > 0).sum())
    rows += r
g0 = A[A.bits == 0]
r = counts(g0, "mini_adjacent:verified")
for x in r:
    x["cp_disc"] = int((A[A.bits == x["bits"]].lb_cp_disc > 0).sum())
rows += r
C = pd.DataFrame(rows)
C.to_csv(f"{OUT}/sign_test_counts.csv", index=False)

# ---------------------------------------------------------------- chain and look-back with the sign test (task level)
T = pd.read_parquet("swebench_tidy.parquet").sort_values(["split", "submission", "instance_id"])
S = pd.read_csv("swebench_submissions.csv", parse_dates=["date"])
ok = S[S.status == "ok"].sort_values(["split", "date", "submission"]).reset_index(drop=True)
Y = {k: g.resolved.values.astype(int) for k, g in T.groupby(["split", "submission"])}


def ev(sp, a, b):
    ya, yb = Y[(sp, a)], Y[(sp, b)]
    return float(evidence_bits(int(((ya == 1) & (yb == 0)).sum()), int(((ya == 0) & (yb == 1)).sum())))


BOARDS = [("verified", "all", ok[ok.split == "verified"]),
          ("verified", "mini-SWE-agent", ok[(ok.split == "verified") & (ok.agent.str.lower() == "mini-swe-agent")]),
          ("lite", "all", ok[ok.split == "lite"]),
          ("multilingual", "all", ok[ok.split == "multilingual"])]
chain, look = [], []
for sp, board, sub in BOARDS:
    sub = sub.reset_index(drop=True)
    for b in BITS:
        cur = sub.loc[0]; k = 0
        for _, s in sub.iloc[1:].iterrows():
            if s.n_resolved > cur.n_resolved and ev(sp, s.submission, cur.submission) >= b + np.log2(1 / DELTA) - 1e-12:
                chain.append(dict(split=sp, board=board, bits=b, frm=cur.submission, to=s.submission,
                                  to_date=s.date.date(), frm_rate=cur.rate, to_rate=s.rate))
                cur = s; k += 1
        if k == 0:
            chain.append(dict(split=sp, board=board, bits=b, frm=None, to=None))
    holders, best = [], -1
    for _, s in sub.iterrows():
        if s.n_resolved > best:
            if holders:
                for b in [0, 8, 16]:
                    back = None
                    for j, h in enumerate(reversed(holders)):
                        if ev(sp, s.submission, h.submission) >= b + np.log2(1 / DELTA) - 1e-12:
                            back = j + 1; break
                    look.append(dict(split=sp, board=board, new=s.submission, new_date=s.date.date(), bits=b,
                                     steps_back=back))
            holders.append(s); best = s.n_resolved
CH = pd.DataFrame(chain); CH.to_csv(f"{OUT}/sign_test_chain.csv", index=False)
LK = pd.DataFrame(look)

with open(f"{OUT}/sign_test_summary.md", "w") as f:
    f.write("# Exact sign test (McNemar) versus the bounds used in the paper (exploratory)\n\n")
    f.write("Certified at budget b iff evidence bits -log2 p >= b + log2(1/delta); delta = 0.05. `cp_disc`: exact\n"
            "discordant-pair bound as in the paper; `mcnemar_mag`: the magnitude bound of the coding studies.\n\n")
    f.write(md(C) + "\n\n")
    f.write("## Greedy certified chain (sign test)\n\n")
    f.write(CH.dropna(subset=["to"]).groupby(["split", "board", "bits"]).size().rename("steps").reset_index()
            .pipe(md) + "\n\n")
    f.write("## Look-back (median records back until certifiable, sign test; jumps never certifiable excluded)\n\n")
    f.write(LK.groupby(["split", "board", "bits"]).steps_back.agg(["median", "count"]).reset_index()
            .pipe(md) + "\n")
print(C.to_string())
print(CH.dropna(subset=["to"]).groupby(["split", "board", "bits"]).size())
print(LK.groupby(["split", "board", "bits"]).steps_back.median())
