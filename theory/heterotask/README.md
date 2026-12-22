# Paired tests under heterogeneous tasks (Appendix "Exact paired tests under heterogeneous tasks")

Numerical checks for Proposition `prop:heterotask` (proofs are in the appendix; `NOTES.md` has the long version).

| Script | What it checks | Output |
|---|---|---|
| `t3_onesided.py`, `t3_corner.py`, `t3_joint.py` | size of the discordant-pair bound (Clopper-Pearson on wins minus losses) under adversarial task-specific win/loss rates | `out/t3_*.out` |
| `reduced.py`, `t1_exhaustive.py` | exhaustive search over the finite family to which the sign-test question reduces | `out/t1_exhaustive.out` |
| `t1_strata.py`, `t2_theta0.py` | stratified searches of the full model; common-win-share case | `out/t1_strata.out`, `out/t2_theta0.out` |
| `sign_size.py` | random and coordinate-ascent search for the worst size of the exact sign test | stdout |
| `make_tables.py` | summary tables used in the appendix | stdout |

Run the shell wrappers with `PY=/path/to/python bash run_t3.sh` etc. Only numpy and scipy are needed.
