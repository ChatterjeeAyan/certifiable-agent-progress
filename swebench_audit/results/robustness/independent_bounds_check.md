# Independent re-run of the betting bounds and Monte Carlo checks

**Scope.** All code here was written for this check: `indep_bounds.py`, `mc_checks.py`, `mc_simA1.py` and `mc_simA1_cell.py`. None of it imports `certbounds.py`, `certlib.py` or `certlib_v2.py`. The data inputs are the stored per-instance outcomes (`swebench_tidy.parquet`). That file was independently rebuilt from `SWE-bench/experiments` at commit `40f164d5`, and the rebuild is identical in all 115,900 rows. Machine-readable results are in `independent_bounds_check.csv` (23 rows) and in the supporting CSVs listed at the end.

## 1. Betting lower bounds (SWE-bench)

The bound was re-implemented from its definition: Waudby-Smith & Ramdas, predictable plug-in hedged capital, one-sided, truncation c = 0.75, averaged over data-independent orderings. Validity of the ordering average follows from Markov's inequality. The capital is monotone in m, so the rejected set is an interval [0, m*]. The implementation asserts this for every call. The new code reports three numbers:
- the stored convention: the smallest non-rejected grid point, which can be optimistic by up to one grid step;
- a conservative grid value: the largest rejected grid point;
- a **refined** value: a second grid inside the bracketing cell, with resolution below 1e-6. This value is conservative and valid.

| check | items | result |
|---|---|---|
| Task-level bound, all record jumps (4 boards, b = 0…64), same orderings | 290 | identical to stored `lb_bet` (max abs. diff. 0) |
| Repository-level bound, all record jumps | 290 | identical to stored `env_lb_bet` (max abs. diff. 0)¹ |
| Per-submission repository bound | 1,355 | identical (max abs. diff. 6e-17) |
| Certified-chain betting steps | 58 | identical; **all 58 remain positive under the refined, conservative bound** |
| Stored minus refined | — | between 0 and +0.001 (≤ 1 grid step). Stored values are slightly optimistic, as the appendix already says |
| Plug-in variance convention: (Xᵢ − μ̂ᵢ₋₁)² (code) vs (Xᵢ − μ̂ᵢ)² (WSR paper) | 290 | max abs. diff. 0.0022 (task), 0.014 (repository); signs agree in 100% of cases. Both are predictable and valid |

¹ The stored jump-level repository bounds come from `paired_env_bounds`. It does not pass `grid=`, so they use the default 2001-point grid. With a 1001-point grid, 97 of 290 values differ by exactly 0.001.

**The four "provisional" chain steps are confirmed.** These are the steps with stored bounds in (0, 0.002]. Their refined conservative bounds are 0.00033 (Verified, b=8), 0.00026 (Verified, b=64), 0.00127 (mini-SWE-agent, b=0) and 0.00170 (Lite, b=16). All are strictly positive, so the "provisional" caveat in App. L and §Limitations can be removed.

**New finding: one Verified betting count depends on the random orderings.** With 20 orderings, the averaged capital is itself a random e-value. On Verified "all" at b = 0:
- The stored seed (0) certifies 4 jumps. Seeds 1, 2 and 3 certify 3 each. With 1,000 orderings (seeds 0 and 1), 3 are certified. This was evaluated for every jump that is positive under at least one of the four 20-ordering seeds; jumps negative under all four seeds were not re-run with 1,000 orderings.
- The jump that changes is `20250430_zencoder_ai` vs `20250415_openhands`. Its bound is +0.0028 at seed 0 and −0.0033, −0.0024, −0.0062 at seeds 1–3. With 1,000 orderings it is −0.0019 and −0.0008.
- With 1,000 orderings the 3 betting-certified jumps are the same 3 that the exact paired bound certifies.
- At b ≥ 8 the counts do not depend on the seed. No repository-level count changes either.
- Lite: `20250114_Isoform` changes in the other direction (+0.0004 and +0.0006 with 1,000 orderings, against −0.0057 at seed 0). Multilingual: 1 of 3 jumps with 1,000 orderings, as stored.
- Any single seed is valid, because the seed does not depend on the data. Choosing among seeds after seeing the results is not valid.
- **Recommendation:** report the Verified betting count at b = 0 as "3 (4 with the 20-ordering average used in the tables; the extra jump is not robust to the random orderings)". Alternatively, recompute the betting columns with 1,000 orderings.

## 2. Monte Carlo coverage checks

### 2a. The 0.01583 vs 0.015625 cell (Thm B.1 exactness, (n, ε) = (6, 1), b = b* − 1e-6). Resolved: Monte Carlo noise, not a validity failure

* **Exact value.** On the extremal instance, D_j ∈ {+1, −1} with probability ½ each. The product ∏(1 + D_j) is 0 unless all six D_j = +1, in which case it is 2⁶ = 64. At b = b* − 1e-6 we have α = 0.015625 + 1.1e-8, so 1/α < 64. T⊗ therefore certifies exactly on the event "all six positive". Its probability is 2⁻⁶ = **0.015625 = α** up to 1.1e-8. The test is valid, and the bound holds with equality, so it is tight.
* **Same-stream reproduction.** Re-drawing with the stored generator (`default_rng(11)`, same call order) gives exactly 0.015828, the stored value. The stored number therefore contains no arithmetic or bookkeeping error. It is one Monte Carlo draw.
* **Size of the deviation.** z = (0.015828 − 0.015625)/√(0.015625 · 0.984375 / 2·10⁶) = **+2.31**, one-sided p = 0.011. Over the three non-degenerate stored cells (z = +0.65, +2.31, −0.93), χ² = 6.65 on 3 d.f., p = 0.084. The cells at b = b* − 0.5 and b* − 1e-6 certify on the same event, so their exact probabilities are identical (0.015625). The two stored estimates (0.015682 and 0.015828) are independent draws of the same quantity.
* **Fresh streams.** 10 independent SFC64 streams × 2·10⁶ replications give a pooled 0.015633 (z = +0.30 against 1/64), with a range of 0.015546–0.015699. At (8, 0.5) the exact value is (2/3)⁸ = 0.0390184 = α. The stored estimate is 0.038891, and fresh streams give 0.039042 (z = +0.55).
* **Replacement text** (App. sharpness "Monte Carlo" paragraph; theory addendum): see `robustness_summary.md` §3.

### 2b. Coverage of the product certificate (24 Beta instances)
On a fresh stream with 2·10⁵ replications per instance, the miscoverage agrees with the stored values (max |z| = 1.50). Every value is ≤ α, and the largest ratio is miscoverage/α = 0.197. The stored maximum of 0.0096 at α = 0.05 is reproduced as 0.0099.

### 2c. Coverage of the betting bound (not checked before)
There are 32 instances. At the repository level they are Beta and two-point {0,1} distributions with n = 12 and 41 and 200 orderings. At the task level they are paired {0, ½, 1} differences with n = 500 and 20 orderings. Each was run at b = 0 and 8. The bound is valid in every instance. The largest miscoverage is 0.013 at α = 0.05 (two-point, p = 0.9, n = 41), and at b = 8 the miscoverage is 0 everywhere.

### 2d. Simulation A1 (coverage under adaptive selection; 45 settings × 1,000 replications)
| quantity | stored min | independent min | max abs. diff. | max abs. z |
|---|---|---|---|---|
| Chernoff-kl, task | 0.994 | 0.994 | 0.004 | 1.42 |
| Thm A.1(a), task | 0.999 | 0.999 | 0.001 | 0.71 |
| environment kl / EB | 1.000 | 1.000 | 0 | 0 |
| naive (no bit charge) | **0.614** | 0.671 | 0.057 | 2.66 |
| task bound read as bound on μ_env | 0.130 | 0.148 | 0.043 | 2.40 |

Across all 45 × 6 comparisons the standardized differences have mean 0.08 and s.d. 1.04, which is consistent with pure Monte Carlo noise. The two extreme cells were re-run with 20,000 replications:
* naive at (ρ, n, m) = (0, 12, 4): **0.6585 (s.e. 0.0034)** independently and 0.6577 with the stored code under a different seed. The stored 0.614 is a −2.9 s.e. draw. **Text change:** "as little as 0.614" → "as little as 0.66".
* task bound read as a bound on μ_env at (0.4, 12, 64): 0.139 (s.e. 0.0024), against 0.130 stored (z = −0.9). The appendix's "as little as 0.13" can stand, or be written as "0.13–0.14".

## Files
`indep_bounds.py`, `mc_checks.py`, `mc_simA1.py`, `mc_simA1_cell.py`; `independent_bounds_check.csv`; `indep_sota_jumps_bet.csv`, `indep_bet_seed_sensitivity.csv`, `indep_bet_1000_orderings.csv`, `mc_simB_exactness.csv`, `mc_simB_coverage.csv`, `mc_betting_coverage.csv`, `mc_simA1_indep.csv`, `mc_simA1_cells.csv`.
