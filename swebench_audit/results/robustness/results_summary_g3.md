# G3 (repository-level positive result on SWE-bench Multilingual): feasibility check, not run

GPU_RUNS.md asks for this check before G3 is run: "Compute the needed per-repository win rate in advance ... If the design
can't reach it, say so rather than running it." This file reports it. No agent was run. Script:
`robustness/g3_power.py` (CPU; seed 20261207); outputs `g3_power_mc.csv`, `g3_power_public_pairs.csv`,
`g3_power_summary.json`.

## What the product certificate needs on SWE-bench Multilingual
* 300 instances in 41 repositories (sizes 1-17, median 7). The product certificate certifies a repository-level gain iff
  sum_j log2(1 + D_j) >= b + log2(1/delta): 6.3, 7.3 and 8.3 bits of capacity at b = 2, 3, 4 (delta = 0.05).
* **Constant gain:** the same per-repository gain must be at least 11.3, 13.2 and 15.1 points in *every* repository
  (b = 2, 3, 4).
* **Instance-level model** (each instance a win w.p. p10, a loss w.p. p01, real repository sizes, 20,000 Monte Carlo
  draws): 80% power needs p10 = 0.16 / 0.18 / 0.20 at b = 2 / 3 / 4 with no losses, and 0.18 / 0.20 / 0.22 with 2% losses.
  At b = 2 the selected configuration must therefore fix about 48 more of the 300 instances than the default (on 16% of
  all instances) while breaking almost none.

## What public data say this takes
Among the 182 ordered pairs of the 14 public Multilingual submissions, 16 have enough capacity at b = 2 and 11 at b = 4.
Every one of them is a **change of model** inside the same mini-SWE-agent harness, mostly against `gpt-5-mini`
(39.7% resolved; 13 of the 16 pairs, +19 to +33 points, 75-105 wins against 3-18 losses); the other 3 are against
`deepseek-3-2` (+12 to +14 points). No pair on the board is a scaffold change
with the model held fixed, so the board offers no evidence that a scaffold search alone reaches the required win rate.

## Decision
G3 was **not run**, for two independent reasons:
1. *Power.* A pre-registered K = 4-16 scaffold search with a fixed open-weight agent would need to raise the resolve rate
   by at least 16 points, with almost no losses, to have 80% power. The only pairs on the public board that clear the bar
   swap a weak frontier model for a strong one. We have no basis to expect a fixed 32B open coding model to gain that
   much from scaffold configuration alone, so the expected result is a non-certificate. GPU_RUNS.md asks us to say so
   rather than run it.
2. *Infrastructure.* The SWE-bench evaluation harness requires Docker per-repository images; the available GPU cluster
   provides Apptainer only, and building and validating that harness was out of scope for the January deadline.
The paper's statement that no top-monotone certificate certifies a new-repository gain on Verified (12 repositories)
stands; for Multilingual the limit (36.7 bits) is not binding at b = 2-4, but the required effect size is far beyond
plausible scaffold-only gains. This is reported in the manuscript as a design calculation, not as an empirical result.
