"""Checks certify.py against numbers published in the paper and stored in this repository.
Run from the repository root:  python certify/test_certify.py"""
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certify as c  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_v3_v4_primary_bounds():
    for f in ["coding_v3_replication/results/certification_results_v3.csv",
              "coding_v4_fresh/results/certification_results_v4.csv"]:
        d = pd.read_csv(os.path.join(ROOT, f))
        d = d[d.arm == "2_struct_certaware"]
        assert len(d) in (6, 9)
        for _, r in d.iterrows():
            L = c.mcnemar_gain_lower(int(r.n10), int(r.n01), int(r.N), float(r.bits))
            assert abs(L - r.L_mcnemar) < 1e-9, (f, r.run, L, r.L_mcnemar)
            assert (L > 0) == bool(r.certified)
            assert c.certifies_sign(r.n10, r.n01, r.bits + 1) == (L > 0)   # magnitude bound = sign test at delta/2


def test_repository_limits():
    assert abs((12 - math.log2(20)) - 7.678) < 1e-3                    # 7.68 bits at n = 12
    assert abs(c.min_env_gain(12) - 0.284) < 1e-3                       # no constant gain below 0.284 at b = 0
    assert math.isinf(c.min_env_gain(12, bits=8))
    n = next(n for n in range(1, 200) if c.min_env_gain(n) <= 0.05)    # 62 repositories for a constant 5% gain
    assert n == 62


def test_wins_needed():
    assert c.wins_needed(0, 4, split=True) == 10                        # v4: 10 clean wins certify at 4 bits
    assert c.wins_needed(0, 0) == 5


def test_swebench_sign_counts():
    d = pd.read_csv(os.path.join(ROOT, "swebench_audit/results/cert_sota_jumps.csv"))
    v = d[(d.split == "verified") & (d.board == "all") & (d.bits == 0)]
    assert len(v) == 32
    got = [sum(c.certifies_sign(r.n10, r.n01, b) for _, r in v.iterrows()) for b in (0, 8, 16, 32)]
    assert got == [9, 2, 1, 0], got


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
