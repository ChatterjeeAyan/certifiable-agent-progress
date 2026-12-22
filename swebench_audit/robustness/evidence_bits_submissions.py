"""Evidence in bits for every parsed public SWE-bench submission (exploratory, added 8 Dec 2026).

For each submission, in date order, compare it with the record holder at that time (the running best by resolved count
among earlier submissions on the same split) and report task-level evidence (-log2 p of the exact sign test) and
repository-level evidence (log2-capital of the product bet on per-repository mean differences). A comparison is
certifiable at budget b iff evidence > b + log2(1/delta) (delta = 0.05: 4.32 bits). See certify/README.md.

Run from swebench_audit/data:  python ../robustness/evidence_bits_submissions.py
Output: ../results/robustness/evidence_bits_submissions.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "certify"))
import certify as c  # noqa: E402

T = pd.read_parquet("swebench_tidy.parquet").sort_values(["split", "submission", "instance_id"])
S = pd.read_csv("swebench_submissions.csv", parse_dates=["date"])
ok = S[S.status == "ok"].sort_values(["split", "date", "submission"]).reset_index(drop=True)
G = {k: g.set_index("instance_id") for k, g in T.groupby(["split", "submission"])}
rows = []
for sp, sub in ok.groupby("split"):
    best = None
    for _, s in sub.iterrows():
        r = dict(split=sp, submission=s.submission, date=s.date.date(), rate=s.rate, attempts=s.attempts)
        if best is not None:
            a, b = G[(sp, s.submission)], G[(sp, best.submission)]
            b = b.loc[a.index]
            ya, yb = a.resolved.values.astype(int), b.resolved.values.astype(int)
            envs = a.repo.values
            out = c.compare(ya, yb, envs)
            r.update(record_at_time=best.submission, record_rate=best.rate, n10=out["n10"], n01=out["n01"],
                     task_evidence_bits=round(out["task_evidence_bits"], 3),
                     env_evidence_bits=round(out["env_evidence_bits"], 3), n_env=out["n_env"],
                     new_record=bool(s.n_resolved > best.n_resolved))
        rows.append(r)
        if best is None or s.n_resolved > best.n_resolved:
            best = s
D = pd.DataFrame(rows)
D.to_csv("../results/robustness/evidence_bits_submissions.csv", index=False)
t = np.log2(20)
for sp, g in D.dropna(subset=["n10"]).groupby("split"):
    print(sp, len(g), "submissions; beat the record at the time with task evidence > 4.32 bits:",
          int((g.task_evidence_bits > t).sum()), "| > 12.32 (b=8):", int((g.task_evidence_bits > 8 + t).sum()),
          "| repository evidence > 4.32:", int((g.env_evidence_bits > t).sum()),
          "| max repository evidence:", g.env_evidence_bits.max())
