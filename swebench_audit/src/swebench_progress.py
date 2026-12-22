"""Second-stage analysis on swebench_tidy.parquet:
 (1) hypothetical 50/50 holdout certificates (pre-specified hash split of instances),
 (2) greedy 'certified-SOTA chain': walk submissions in date order and accept a new
     certified state of the art only when the paired lower bound on its improvement over
     the current certified leader is > 0 (per estimand, method and bit budget),
 (3) look-back: for each point-estimate SOTA jump, how many SOTA steps back one must go
     before the improvement becomes certifiable,
 (4) half-widths (point estimate minus certificate) of paired comparisons.
Outputs: cert_holdout.csv, cert_chain.csv, cert_lookback.csv, cert_widths.csv
"""
import os, sys, hashlib
import numpy as np, pandas as pd
sys.path.append(os.getcwd())
import certbounds as cb

DELTA = 0.05
BITS = [0, 8, 16, 32, 64]

T = pd.read_parquet("swebench_tidy.parquet").sort_values(["split", "submission", "instance_id"])
S = pd.read_csv("swebench_submissions.csv", parse_dates=["date"])
ok = S[S.status == "ok"].sort_values(["split", "date", "submission"]).reset_index(drop=True)
Y = {k: g.resolved.values.astype(int) for k, g in T.groupby(["split", "submission"])}
M = {k: g.groupby("repo").resolved.mean().sort_index().values for k, g in T.groupby(["split", "submission"])}

# ---------------------------------------------------------------- (1) holdout
inst = T.drop_duplicates(["split", "instance_id"])[["split", "instance_id"]].copy()
inst["half"] = inst.instance_id.map(lambda s: int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2)
H = T.merge(inst, on=["split", "instance_id"])
rows = []
for (sp, sub), g in H.groupby(["split", "submission"]):
    h = g[g.half == 1]; n = len(h); k = int(h.resolved.sum())
    rows.append(dict(split=sp, submission=sub, n_holdout=n, holdout_rate=k / n,
                     lb_holdout_cp=float(cb.cp_lower(k, n, DELTA)),
                     lb_holdout_kl=float(cb.kl_inv_lower(k / n, cb.maurer_c(n, DELTA))[0])))
pd.DataFrame(rows).to_csv("cert_holdout.csv", index=False)


# ---------------------------------------------------------------- comparison oracles
def lb(method, sp, a, b, bits):
    if method == "task_cp_disc":
        return cb.paired_task_bounds(Y[(sp, a)], Y[(sp, b)], DELTA, bits)["lb_cp_disc"]
    if method == "task_bet":
        z = (Y[(sp, a)] - Y[(sp, b)] + 1) / 2
        return 2 * cb.betting_lower(z, DELTA, bits, n_perm=20, grid=2001) - 1
    if method == "env_bet":
        z = (M[(sp, a)] - M[(sp, b)] + 1) / 2
        return 2 * cb.betting_lower(z, DELTA, bits, n_perm=200, grid=1001) - 1
    if method == "env_kl":
        z = (M[(sp, a)] - M[(sp, b)] + 1) / 2
        return 2 * cb.kl_lower_bounded(z, DELTA, bits) - 1
    raise ValueError(method)


BOARDS = [("verified", "all", ok[ok.split == "verified"]),
          ("verified", "mini-SWE-agent", ok[(ok.split == "verified") & (ok.agent.str.lower() == "mini-swe-agent")]),
          ("lite", "all", ok[ok.split == "lite"]),
          ("multilingual", "all", ok[ok.split == "multilingual"])]
METHODS = ["task_cp_disc", "task_bet", "env_bet"]

# ---------------------------------------------------------------- (2) greedy certified chain
chain = []
for sp, board, sub in BOARDS:
    sub = sub.reset_index(drop=True)
    # point-estimate SOTA chain for reference
    best = -1; n_pe = 0
    for _, s in sub.iterrows():
        if s.n_resolved > best:
            n_pe += (best >= 0); best = s.n_resolved
    for meth in METHODS:
        for bits in BITS:
            cur = sub.loc[0]; steps = []
            for _, s in sub.iloc[1:].iterrows():
                key_rate = (M[(sp, s.submission)].mean() > M[(sp, cur.submission)].mean()) if meth.startswith("env") \
                    else (s.n_resolved > cur.n_resolved)
                if not key_rate:
                    continue
                v = lb(meth, sp, s.submission, cur.submission, bits)
                if v > 0:
                    steps.append(dict(split=sp, board=board, method=meth, bits=bits, frm=cur.submission,
                                      to=s.submission, to_date=s.date, frm_rate=cur.rate, to_rate=s.rate, lb=v))
                    cur = s
            chain += steps or [dict(split=sp, board=board, method=meth, bits=bits, frm=None, to=None)]
            print(sp, board, meth, bits, "certified steps:", len(steps), "| point-estimate SOTA steps:", n_pe, flush=True)
C = pd.DataFrame(chain); C.to_csv("cert_chain.csv", index=False)

# ---------------------------------------------------------------- (3) look-back for each SOTA jump (task-level CP-discordant)
look = []
for sp, board, sub in BOARDS:
    sub = sub.reset_index(drop=True)
    holders = []; best = -1
    for _, s in sub.iterrows():
        if s.n_resolved > best:
            if holders:
                for bits in [0, 8, 16]:
                    back = None
                    for j, h in enumerate(reversed(holders)):
                        if lb("task_cp_disc", sp, s.submission, h.submission, bits) > 0:
                            back = j + 1; break
                    look.append(dict(split=sp, board=board, new=s.submission, new_date=s.date, new_rate=s.rate,
                                     bits=bits, steps_back=back, n_prev_holders=len(holders)))
            holders.append(s); best = s.n_resolved
pd.DataFrame(look).to_csv("cert_lookback.csv", index=False)
print("done")
