"""Study A5 certificates and the pre-registered selection rule (prereg Sec. 5).

Environment level (primary): per-scene mean differences D_j = Z_j(h) - Z_j(c00) over the 72 SEARCH scenes;
predictable-plug-in betting bound (certbounds.betting_lower, 200 fixed orderings, seed 0) at level delta 2^-b.
Task level (secondary): exact conditional McNemar size bound and sign-test evidence, from certify/certify.py.
"""
import math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certbounds as cb
import menu5 as M

DELTA, MENU_BITS = 0.05, 4.0
CIDS = [c["cid"] for c in M.CONFIGS]


# ------------------------------------------------------------------ task level (copied from certify/certify.py)
from scipy import stats
LOG2 = math.log(2)

def evidence_bits(n10, n01):
    n10, n01 = int(n10), int(n01)
    if n10 == 0:
        return 0.0
    return float(-stats.binom.logsf(n10 - 1, n10 + n01, 0.5) / LOG2)

def _cp_lower(k, n, a):
    if k <= 0:
        return 0.0
    la, lo, hi = math.log(a), 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if stats.binom.logsf(k - 1, n, mid) >= la: hi = mid
        else: lo = mid
    return lo

def _cp_upper(k, n, a):
    if k >= n:
        return 1.0
    la, lo, hi = math.log(a), 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if stats.binom.logcdf(k, n, mid) < la: hi = mid
        else: lo = mid
    return hi

def mcnemar_gain_lower(n10, n01, N, bits=0.0, delta=DELTA):
    a = delta * 2.0 ** (-bits)
    nd = n10 + n01
    if nd == 0:
        return -_cp_upper(0, N, a / 2)
    th = _cp_lower(n10, nd, a / 2)
    return _cp_lower(nd, N, a / 2) * (2 * th - 1) if th > 0.5 else _cp_upper(nd, N, a / 2) * (2 * th - 1)

def product_evidence_bits(D):
    D = np.asarray(D, float)
    with np.errstate(divide="ignore"):
        return float(np.log2(1 + D).sum())


# ------------------------------------------------------------------ matrices
def matrices(eps, split):
    """success[cid][task_id], scene_of[task_id] for one run and split."""
    S, scene = {}, {}
    for e in eps:
        if e["split"] != split:
            continue
        S.setdefault(e["config"], {})[e["task_id"]] = e["success"]
        scene[e["task_id"]] = e["scene"]
    return S, scene


def scene_means(S_c, scene, tasks):
    by = {}
    for t in tasks:
        by.setdefault(scene[t], []).append(S_c[t])
    keys = sorted(by)
    return keys, np.array([np.mean(by[k]) for k in keys])


def compare(S, scene, a, b="c00", bits=MENU_BITS, n_perm=200):
    tasks = sorted(set(S[a]) & set(S[b]))
    ya = np.array([S[a][t] for t in tasks]); yb = np.array([S[b][t] for t in tasks])
    n10 = int(((ya == 1) & (yb == 0)).sum()); n01 = int(((ya == 0) & (yb == 1)).sum())
    _, za = scene_means(S[a], scene, tasks); _, zb = scene_means(S[b], scene, tasks)
    env = cb.paired_env_bounds(za, zb, DELTA, bits, n_perm=n_perm) if math.isfinite(bits) else None
    D = za - zb
    return dict(config=a, base=b, bits=bits, N=len(tasks), n_env=len(za), succ=float(ya.mean()), succ_base=float(yb.mean()),
                gain_task=float(ya.mean() - yb.mean()), gain_env=float(D.mean()), n10=n10, n01=n01,
                ev_task_bits=evidence_bits(n10, n01), L_task_mcnemar=mcnemar_gain_lower(n10, n01, len(tasks), bits),
                ev_env_product_bits=product_evidence_bits(D),
                L_env_bet=env["lb_bet"] if env else float("nan"), L_env_kl=env["lb_kl"] if env else float("nan"),
                L_env_eb=env["lb_eb"] if env else float("nan"),
                env_better=int((D > 0).sum()), env_worse=int((D < 0).sum()))


def select(eps):
    """Pre-registered rule: among the 15 non-default configurations, the one with the largest environment-level
    betting bound at 4 bits over c00 (ties: smaller index). Returns the selection record."""
    S, scene = matrices(eps, "search")
    rows = [compare(S, scene, c) for c in CIDS[1:]]
    best = max(rows, key=lambda r: (r["L_env_bet"], -CIDS.index(r["config"])))
    return dict(selected=best["config"], L_env_bet=best["L_env_bet"], L_task_mcnemar=best["L_task_mcnemar"],
                gain_env=best["gain_env"], gain_task=best["gain_task"], table=rows)
