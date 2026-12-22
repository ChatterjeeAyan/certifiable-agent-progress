"""Study R6 certificates and selection rule. D_j = mean success difference (configuration - c00) in repository j."""
import math, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certbounds as cb
DELTA, MENU = 0.05, 4.0
def L_bet(D, b, n_perm=200): return 2 * cb.betting_lower((np.asarray(D) + 1) / 2, DELTA, b, n_perm=n_perm) - 1
def L_kl(D, b): return 2 * cb.kl_lower_bounded((np.asarray(D) + 1) / 2, DELTA, b) - 1
def L_eb(D, b): return 2 * cb.eb_lower((np.asarray(D) + 1) / 2, DELTA, b) - 1
def prod_bits(D):
    with np.errstate(divide="ignore"): return float(np.log2(1 + np.asarray(D)).sum())
def L_t(D, b):
    D = np.asarray(D); n = len(D); return float(D.mean() - stats.t.isf(DELTA * 2.0 ** -b, n - 1) * D.std(ddof=1) / math.sqrt(n))
def t_bits(D):
    D = np.asarray(D); n = len(D); return float(-stats.t.logsf(D.mean() / (D.std(ddof=1) / math.sqrt(n)), n - 1) / math.log(2))
def cpl(k, n, a): return 0.0 if k <= 0 else float(stats.beta.ppf(a, k, n - k + 1))
def cpu(k, n, a): return 1.0 if k >= n else float(stats.beta.isf(a, k + 1, n - k))
def L_mc(n10, n01, N, b):
    a = DELTA * 2.0 ** -b / 2; nd = n10 + n01
    if nd == 0: return -cpu(0, N, a)
    th = cpl(n10, nd, a); return (cpl(nd, N, a) if th > .5 else cpu(nd, N, a)) * (2 * th - 1)
def L_dp(n10, n01, N, b): a = DELTA * 2.0 ** -b / 2; return cpl(n10, N, a) - cpu(n01, N, a)
def matrix(rows, split):
    """-> cids, envs, D[cid, env], per-task success dict. rows: dicts with config, env, task_id, split, success."""
    S, E = {}, {}
    for r in rows:
        if r["split"] == split: S.setdefault(r["config"], {})[r["task_id"]] = r["success"]; E[r["task_id"]] = r["env"]
    T = sorted(E); envs = sorted(set(E.values())); cids = sorted(c for c in S if c != "c00"); ix = {e: i for i, e in enumerate(envs)}
    e = np.array([ix[E[t]] for t in T]); cnt = np.bincount(e, minlength=len(envs)); b = np.array([S["c00"][t] for t in T], float)
    D = np.array([np.bincount(e, weights=np.array([S[c][t] for t in T]) - b, minlength=len(envs)) / cnt for c in cids])
    return cids, envs, D, S, T
def select(cids, D, b=MENU, n_perm=200):
    L = [L_bet(d, b, n_perm) for d in D]; k = int(np.argmax(L)); return k, L   # argmax = first = smallest index
