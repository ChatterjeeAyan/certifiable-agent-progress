#!/usr/bin/env python3
"""certify: bit accounting for benchmark claims about adaptively selected agents.

Every paired comparison has an *evidence budget* in bits; selection spends bits from it. A claim "A beats B" made
after a search charged b bits (b = -log2 of the prior mass of the selected comparison, e.g. log2 K for a pre-listed
grid of K configurations) is certified at level delta iff

    task level        e_task = -log2 P(Bin(n10 + n01, 1/2) >= n10)            >= b + log2(1/delta)   (exact sign test)
    repository level  e_env  = sum_j log2(1 + D_j)                            >= b + log2(1/delta)   (product certificate)

where n10 / n01 are tasks only A / only B solved and D_j in [-1, 1] the per-repository difference in mean success.
The sign test certifies the sign of the task-level gain (Model T: i.i.d. tasks). For a lower bound on its size, the
exact conditional McNemar bound below needs e_task >= b + log2(2/delta). The product bet earns at most one bit per
repository (e_env <= n), and no top-monotone certificate certifies a repository-level claim once
b > n - log2(1/delta) (paper, Prop. 1; 7.68 bits for SWE-bench Verified's 12 repositories). The product certificate
attains this limit exactly at constant gains (Thm. 3). At delta = 0.05 the task-level inequality is never an equality.
Evidence as the log of an e-value is standard (Shafer 2021; Vovk and Wang 2021); the bit charge is a prior-weighted
Bonferroni correction.

Usage
  certify.py compare OUTCOMES.csv [--a COL] [--b COL] [--env COL] [--bits B] [--delta D]
      OUTCOMES.csv has one row per task with 0/1 columns for the two systems (default names: system, baseline)
      and, optionally, an environment/repository column.
  certify.py plan [--bits 0 4 8 16 32] [--losses 0 1 2 5 10] [--repos 12 20 50 100] [--delta D]
      wins needed at the task level and the smallest constant per-repository gain certifiable at each budget.
  certify.py price (--grid K | --lm-bits B) [--mixture W --grid K --lm-bits B]
      bits charged for a selection: log2 K for a pre-listed grid of K settings; the LM description length B for
      free text; under a hierarchical prior W * Uniform(grid) + (1 - W) * LM, -log2(W / K) for a grid entry and
      -log2((1 - W) 2^-B) for a text change. The prior must be written down before the evaluation data are seen.

Library: evidence_bits, wins_needed, mcnemar_gain_lower, product_evidence_bits, product_lcb, min_env_gain.
Same definitions as coding_v*/harness/certs.py and theory/src/certlib_v2.py (tested in test_certify.py).
"""
import argparse
import csv
import json
import math
import sys

import numpy as np
from scipy import stats

LOG2 = math.log(2)


# ------------------------------------------------------------------------------------------------ task level
def evidence_bits(n10, n01):
    """-log2 of the exact one-sided sign-test p-value P(Bin(n10 + n01, 1/2) >= n10)."""
    n10, n01 = int(n10), int(n01)
    if n10 == 0:
        return 0.0
    return float(-stats.binom.logsf(n10 - 1, n10 + n01, 0.5) / LOG2)


def certifies_sign(n10, n01, bits=0.0, delta=0.05):
    return evidence_bits(n10, n01) >= bits + math.log2(1 / delta) - 1e-12


def wins_needed(losses, bits=0.0, delta=0.05, split=False):
    """Smallest n10 that certifies with n01 = losses at budget `bits` (sign test; split=True: magnitude bound)."""
    need = bits + math.log2((2 if split else 1) / delta) - 1e-12
    w = 1
    while evidence_bits(w, losses) < need:
        w += 1
    return w


def _cp_lower(k, n, a):
    if k <= 0:
        return 0.0
    if a > 1e-12:
        v = float(stats.beta.ppf(a, k, n - k + 1))
        if np.isfinite(v):
            return v
    la, lo, hi = math.log(a), 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if stats.binom.logsf(k - 1, n, mid) >= la:
            hi = mid
        else:
            lo = mid
    return lo


def _cp_upper(k, n, a):
    if k >= n:
        return 1.0
    if a > 1e-12:
        v = float(stats.beta.ppf(1 - a, k + 1, n - k))
        if np.isfinite(v):
            return v
    la, lo, hi = math.log(a), 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if stats.binom.logcdf(k, n, mid) < la:
            hi = mid
        else:
            lo = mid
    return hi


def mcnemar_gain_lower(n10, n01, N, bits=0.0, delta=0.05):
    """Exact conditional McNemar lower bound on the task-level gain p10 - p01 at level delta 2^-bits.
    Positive iff evidence_bits(n10, n01) >= bits + log2(2/delta)."""
    a = delta * 2.0 ** (-bits)
    nd = n10 + n01
    if nd == 0:
        return -_cp_upper(0, N, a / 2)
    th = _cp_lower(n10, nd, a / 2)
    return _cp_lower(nd, N, a / 2) * (2 * th - 1) if th > 0.5 else _cp_upper(nd, N, a / 2) * (2 * th - 1)


# ------------------------------------------------------------------------------------------------ repository level
def product_evidence_bits(D):
    """sum_j log2(1 + D_j): log2 of the product (Kelly) bettor's final capital against Delta_env <= 0."""
    D = np.asarray(D, float)
    with np.errstate(divide="ignore"):
        return float(np.log2(1 + D).sum())


def product_lcb(D, bits=0.0, delta=0.05):
    """(alpha prod_j (1 + D_j))^(1/n) - 1, a valid level-alpha lower bound on Delta_env (paper Thm. 3)."""
    D = np.asarray(D, float)
    alpha = delta * 2.0 ** (-bits)
    with np.errstate(divide="ignore"):
        return float(np.exp((math.log(alpha) + np.log1p(D).sum()) / len(D)) - 1)


def min_env_gain(n, bits=0.0, delta=0.05):
    """Smallest constant per-repository gain the product certificate certifies with n repositories (inf if none)."""
    eps = 2.0 ** ((bits + math.log2(1 / delta)) / n) - 1
    return eps if eps <= 1 else math.inf


# ------------------------------------------------------------------------------------------------ CLI
def _read(path, a, b, env):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("empty file")
    for c in [a, b] + ([env] if env else []):
        if c not in rows[0]:
            sys.exit(f"column {c!r} not in {list(rows[0])}")
    ya = np.array([int(float(r[a])) for r in rows])
    yb = np.array([int(float(r[b])) for r in rows])
    if not set(np.unique(np.r_[ya, yb])) <= {0, 1}:
        sys.exit("outcomes must be 0/1 (one designated run per task, fixed before selection; see assumption A2)")
    envs = np.array([r[env] for r in rows]) if env else None
    return ya, yb, envs


def compare(ya, yb, envs=None, bits=0.0, delta=0.05):
    """All quantities reported by `compare`, as a dict."""
    N = len(ya)
    n10 = int(((ya == 1) & (yb == 0)).sum())
    n01 = int(((ya == 0) & (yb == 1)).sum())
    e = evidence_bits(n10, n01)
    t = math.log2(1 / delta)
    out = dict(N=N, success_a=float(ya.mean()), success_b=float(yb.mean()), n10=n10, n01=n01, bits=bits, delta=delta,
               task_evidence_bits=e, task_spendable_bits_sign=e - t, task_spendable_bits_size=e - t - 1,
               task_sign_certified=bool(e > bits + t - 1e-12),
               task_mcnemar_lower=mcnemar_gain_lower(n10, n01, N, bits, delta))
    if envs is not None:
        keys = sorted(set(envs))
        D = np.array([ya[envs == k].mean() - yb[envs == k].mean() for k in keys])
        ee = product_evidence_bits(D)
        out.update(n_env=len(keys), env_gain=float(D.mean()), env_worse=int((D < 0).sum()), env_better=int((D > 0).sum()),
                   env_evidence_bits=ee, env_spendable_bits=ee - t, env_certified=bool(ee > bits + t - 1e-12),
                   env_product_lower=product_lcb(D, bits, delta), env_max_bits=len(keys) - t)
    return out


def cmd_price(args):
    if args.mixture is not None:
        if args.grid is None or args.lm_bits is None:
            sys.exit("--mixture needs both --grid and --lm-bits")
        w = args.mixture
        print(f"grid entry: {-math.log2(w / args.grid):.2f} bits; text change: "
              f"{-math.log2((1 - w) * 2.0 ** (-args.lm_bits)):.2f} bits")
    elif args.grid is not None:
        print(f"grid of {args.grid}: {math.log2(args.grid):.2f} bits")
    elif args.lm_bits is not None:
        print(f"free text: {args.lm_bits:.2f} bits (its description length under the LM prior)")
    else:
        sys.exit("give --grid, --lm-bits, or --mixture with both")


def cmd_compare(args):
    ya, yb, envs = _read(args.outcomes, args.a, args.b, args.env)
    if args.json:
        print(json.dumps(compare(ya, yb, envs, args.bits, args.delta), indent=2))
        return
    N = len(ya)
    n10 = int(((ya == 1) & (yb == 0)).sum())
    n01 = int(((ya == 0) & (yb == 1)).sum())
    e = evidence_bits(n10, n01)
    t = math.log2(1 / args.delta)
    print(f"tasks N = {N}; {args.a} = {ya.mean():.4f}, {args.b} = {yb.mean():.4f}, gain = {ya.mean() - yb.mean():+.4f}")
    print(f"wins n10 = {n10}, losses n01 = {n01}")
    print(f"task-level evidence  e = -log2 p(sign test) = {e:.2f} bits")
    print(f"  spendable on selection: {e - t:.2f} bits (sign), {e - t - 1:.2f} bits (with a size bound)")
    print(f"  at b = {args.bits:g} bits: sign certified = {e >= args.bits + t - 1e-12}; "
          f"McNemar lower bound on gain = {mcnemar_gain_lower(n10, n01, N, args.bits, args.delta):+.4f}")
    if envs is not None:
        keys = sorted(set(envs))
        D = np.array([ya[envs == k].mean() - yb[envs == k].mean() for k in keys])
        ee = product_evidence_bits(D)
        print(f"repositories n = {len(keys)}; equal-weight gain = {D.mean():+.4f}; worse on {int((D < 0).sum())}, "
              f"better on {int((D > 0).sum())}")
        print(f"repository-level evidence  e = sum log2(1 + D_j) = {ee:.2f} bits "
              f"(ceiling n = {len(keys)}; spendable {ee - t:.2f} bits)")
        print(f"  at b = {args.bits:g} bits: certified = {ee >= args.bits + t - 1e-12}; "
              f"product lower bound = {product_lcb(D, args.bits, args.delta):+.4f}")
        print(f"  no repository-level claim can be certified above b = {len(keys) - t:.2f} bits "
              f"by any top-monotone certificate")


def cmd_plan(args):
    t = math.log2(1 / args.delta)
    print(f"delta = {args.delta}. Task level: wins n10 needed (exact sign test; in brackets, with a size bound)")
    print("losses n01 | " + " | ".join(f"b={b:g}" for b in args.bits))
    for l in args.losses:
        print(f"{l:10d} | " + " | ".join(f"{wins_needed(l, b, args.delta)} ({wins_needed(l, b, args.delta, True)})"
                                        for b in args.bits))
    print("\nRepository level: smallest constant per-repository gain certifiable (product certificate; - = none)")
    print("repos n | " + " | ".join(f"b={b:g}" for b in args.bits) + " | max bits")
    for n in args.repos:
        cells = [min_env_gain(n, b, args.delta) for b in args.bits]
        print(f"{n:7d} | " + " | ".join("-" if math.isinf(c) else f"{c:.3f}" for c in cells) + f" | {n - t:.2f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="evidence bits and certificates for one paired comparison")
    c.add_argument("outcomes")
    c.add_argument("--a", default="system")
    c.add_argument("--b", default="baseline")
    c.add_argument("--env", default=None)
    c.add_argument("--bits", type=float, default=0.0)
    c.add_argument("--delta", type=float, default=0.05)
    c.add_argument("--json", action="store_true", help="print all quantities as JSON")
    c.set_defaults(f=cmd_compare)
    r = sub.add_parser("price", help="bits charged for a selection under a grid, LM or mixture prior")
    r.add_argument("--grid", type=int, default=None, help="number K of pre-listed settings")
    r.add_argument("--lm-bits", type=float, default=None, help="LM description length of a text change, in bits")
    r.add_argument("--mixture", type=float, default=None, help="weight W of the grid component")
    r.set_defaults(f=cmd_price)
    q = sub.add_parser("plan", help="wins needed and minimum certifiable repository gain per bit budget")
    q.add_argument("--bits", type=float, nargs="+", default=[0, 4, 8, 16, 32])
    q.add_argument("--losses", type=int, nargs="+", default=[0, 1, 2, 5, 10, 20])
    q.add_argument("--repos", type=int, nargs="+", default=[12, 20, 50, 100])
    q.add_argument("--delta", type=float, default=0.05)
    q.set_defaults(f=cmd_plan)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
