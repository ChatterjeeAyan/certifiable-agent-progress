"""Robustness analyses for the SWE-bench retrospective (Verified).
Re-uses certbounds.py (the paper's certificate code) for the certificates themselves;
the independent re-implementation of the betting bound lives in indep_bounds.py.
"""
import numpy as np, pandas as pd
import certbounds as cb

DELTA = 0.05
BITS = (0, 8, 16)


def repo_of(iid):
    org, rest = iid.split("__", 1)
    return org + "/" + rest.rsplit("-", 1)[0]


def task_lb(ya, yb, b):
    return cb.paired_task_bounds(ya, yb, DELTA, b)["lb_cp_disc"]


def task_bet(ya, yb, b):
    z = (ya - yb + 1) / 2
    return 2 * cb.betting_lower(z, DELTA, b, n_perm=20, grid=2001) - 1


def env_lbs(ma, mb, b):
    e = cb.paired_env_bounds(ma, mb, DELTA, b, n_perm=200)
    return max(e["lb_kl"], e["lb_eb"], e["lb_bet"])


def cp_disc_from_counts(n10, n01, N, b):
    a = DELTA * 2.0 ** (-b)
    return float(cb.cp_lower(n10, N, a / 2) - cb.cp_upper(n01, N, a / 2))


def imputed_range(kA, kB, N, b):
    """Range of the paired CP-discordant lower bound over all joint outcome tables consistent with
    the margins kA (new) and kB (previous): n10 - n01 = kA - kB, 0 <= n01 <= min(kB, N - kA)."""
    d = kA - kB
    lo01 = max(0, -d); hi01 = min(kB, N - kA)
    vals = [cp_disc_from_counts(n01 + d, n01, N, b) for n01 in range(lo01, hi01 + 1)]
    return min(vals), max(vals)


def record_chain(subs):
    """subs: DataFrame sorted by (date, submission) with column k (resolved count).
    Returns list of (new_idx, prev_idx) point-estimate record jumps (strict improvement)."""
    best = None; out = []
    for i, s in subs.iterrows():
        if best is None:
            best = i; continue
        if s.k > subs.loc[best, "k"]:
            out.append((i, best)); best = i
    return out


def analyse_board(subs, Y, M, N=500, with_bet=True, with_env=True, since="2024-01-01"):
    """subs: DataFrame (index 0..), columns submission, date, k, has_pi (per-instance available).
    Y: dict submission -> 0/1 vector over sorted instance ids; M: dict submission -> per-repo means.
    Returns per-jump rows."""
    subs = subs.sort_values(["date", "submission"]).reset_index(drop=True)
    rows = []
    for i, j in record_chain(subs):
        a, p = subs.loc[i], subs.loc[j]
        if a.date < pd.Timestamp(since):
            continue
        r = dict(new=a.submission, prev=p.submission, new_date=a.date, new_rate=a.k / N, prev_rate=p.k / N,
                 imputed=not (a.has_pi and p.has_pi))
        for b in BITS:
            if a.has_pi and p.has_pi:
                v = task_lb(Y[a.submission], Y[p.submission], b)
                r[f"cp_b{b}"] = v; r[f"cp_lo_b{b}"] = v; r[f"cp_hi_b{b}"] = v
                if with_bet:
                    r[f"bet_b{b}"] = task_bet(Y[a.submission], Y[p.submission], b)
                if with_env:
                    r[f"env_b{b}"] = env_lbs(M[a.submission], M[p.submission], b)
            else:
                lo, hi = imputed_range(int(a.k), int(p.k), N, b)
                r[f"cp_b{b}"] = np.nan; r[f"cp_lo_b{b}"] = lo; r[f"cp_hi_b{b}"] = hi
                r[f"bet_b{b}"] = np.nan; r[f"env_b{b}"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def greedy_chain(subs, Y, b, N=500):
    """Greedy certified chain (exact paired CP), as in swebench_progress.py; per-instance data required."""
    subs = subs[subs.has_pi].sort_values(["date", "submission"]).reset_index(drop=True)
    cur = subs.loc[0]; steps = 0
    for _, s in subs.iloc[1:].iterrows():
        if s.k > cur.k and task_lb(Y[s.submission], Y[cur.submission], b) > 0:
            steps += 1; cur = s
    return steps
