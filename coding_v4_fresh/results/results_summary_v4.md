# Coding v4 results: larger open agents, fresh LiveCodeBench tasks, compute-matched control

Pre-registration: `prereg/preregistration_v4.md`, frozen 2026-12-07 07:29:07 UTC (`prereg/hashes_v4.txt`), before any v4
agent call on a pool task. All 9 pre-registered runs completed in one job (2026-12-07 07:30-19:17 UTC, one A100-80GB),
49,805 model requests, 0 request errors, 0 context overflows, no task cut (the cut rule was not triggered). Analysis by the
frozen scripts (`harness/run_analysis4.py`, `make_tables4.py`, `make_figures4.py`); outputs in `results/` and `figures/`.
All timestamps in the distributed logs and in `results/selections_v4.jsonl` are UTC (the runner wrote local time; the
distributed copies were converted, nothing else changed).

Search split N = 234 tasks per run, sealed split 105, delta = 0.05, gains in percentage points over the one-call default.

## Pre-registered endpoints

| Endpoint | Pre-registered criterion | Result | Met? |
|---|---|---|:-:|
| **PRIMARY** | arm 2 certifies L > 0 (exact McNemar, b = 4) in >= 7 of 9 runs | **8 of 9** | **yes** |
| S1 magnitude | median arm-2 L >= 2.0 points | 0.79 points | **no** |
| S2 prior contrast | arm 7 certifies in 0 runs; arm 5 in fewer runs than arm 2 | 0 of 9; 0 vs 8 | yes |
| S3 sealed validation | coverage >= 95%, no strict violation (45 comparisons) | 45 of 45, 0 strict | yes |
| S4 holdout | arm 2 certifies in at least as many runs as arm 6 (structured) | 8 vs 3 | yes |
| S5 environment level | arm-2 configuration over 78 contests (Chernoff-kl, b = 4); expected to fail | 0 of 9 (betting: 0 of 9) | as expected |
| S6 compute-matched | number of runs in which arm 9 certifies (no directional prediction) | **3 of 9** | (count) |

### Per run (arm 2 = arm 3 in every run)

| Run | default | arm-2 configuration | gain | n10/n01 | **L @ 4 bits** | LM price (bits, L) | k* | gain vs cm_k* | **L vs cm_k*** | sealed gain | sealed gain vs cm_k* |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 7B s0 | 16.7 | resample/vis/3 | +9.0 | 21/0 | **+2.1** | 372, -78.2 | 4 | +4.7 | -0.1 | +7.6 | +6.7 |
| 7B s1 | 17.9 | resample/vis/3 | +7.3 | 17/0 | **+1.2** | 372, -76.7 | 4 | +5.1 | **+0.1** | +5.7 | -1.0 |
| 7B s2 | 15.8 | resample/self/3 | +6.0 | 14/0 | **+0.6** | 470, -82.0 | 5 | +1.7 | -5.9 | +6.7 | +1.9 |
| 14B s0 | 23.1 | resample/self/3 | +6.4 | 15/0 | **+0.8** | 470, -82.4 | 5 | +4.7 | -0.1 | +4.8 | +6.7 |
| 14B s1 | 23.9 | resample/self/3 | +6.4 | 15/0 | **+0.8** | 470, -82.4 | 5 | +3.4 | -3.3 | +3.8 | +1.9 |
| 14B s2 | 23.1 | resample/vis/3 | +5.1 | 12/0 | **+0.3** | 372, -74.5 | 4 | +3.8 | -1.4 | +6.7 | +3.8 |
| 32B s0 | 29.9 | resample/vis/3 | +4.3 | 10/0 | **+0.1** | 372, -73.6 | 4 | +5.1 | **+0.3** | +6.7 | +6.7 |
| 32B s1 | 29.5 | resample/vis/3 | +3.4 | 8/0 | -0.9 | 372, -72.5 | 4 | +3.8 | -2.1 | +5.7 | +1.0 |
| 32B s2 | 26.5 | repair/vis/3 | +6.8 | 16/0 | **+1.0** | 339, -73.5 | 4 | +6.4 | **+0.4** | +4.8 | +2.9 |

* **Primary endpoint met (8 of 9).** The single miss, 32B seed 1, has 8 wins and no losses; with no losses the 4-bit
  McNemar bound needs at least 10 wins at N = 234.
* **S1 not met.** Gains are +3.4 to +9.0 points (v3: +8.9 to +16.4) and the certified bounds are small (+0.1 to +2.1;
  median over 9 runs +0.79). Every selected configuration has **no losses** against the default (n01 = 0 in 9 of 9 runs),
  which is why small win counts still certify.
* **S2.** The same configurations priced as text (339-470 bits under the 7B prior; 301-463 under 32B; 134-250 with the knob
  menu in context, arm 7c) certify in 0 of 9 runs each (L between -82 and -42 points). Certification-aware free-text search
  (arm 5) certifies 0 of 9.
* **S3.** All 45 pre-registered sealed-task comparisons (success of arms 1-3 and gain of arms 2-3 in each run) are covered.
  The sealed gain of the selected configuration is +3.8 to +7.6 points, above its certified bound in every run and below its
  search estimate in 5 of 9.
* **Correction (filed 2026-12-08, `prereg/correction_v4_2026-12-08.md`).** The pre-registration says the pool was released
  after all three agents. That holds for Qwen2.5-Coder-7B-Instruct (September 2024) but not for the 14B and 32B models, whose
  weights were published in November 2024 (repositories created 2024-11-06). 61 pool problems (42 search, 19 sealed) have
  earlier contest dates. Exploratory check: restricted to the 192 search problems dated 2024-11-06 or later, all 8 certified
  runs still certify (n01 = 0 in every run).
* **S6 (compute-matched).** The compute-matched default draws k* independent default samples and keeps the program chosen by
  execution-based majority vote on the public test inputs. Against it the selected configuration still gains +1.7 to +6.4
  points on the search tasks (n10/n01 from 8/4 to 17/2), but the 4-bit bound is positive in only **3 of 9 runs** (7B s1, 32B s0,
  32B s2; +0.1 to +0.4 points). The gain over cm_k* on the sealed tasks is -1.0 to +6.7 points (positive in 8 of 9). **In 6 of
  9 runs the certified gain is not certified to survive compute matching**; the paper may call a gain "compute-matched" only for
  the 3 runs above. In the one run where it certified (7B s1) the sealed estimate (-1.0) is below the search bound (+0.1); this is
  not a pre-registered comparison and not a strict violation (one-sided 95% upper bound +6.6).

## Secondary pre-specified quantities
* Holdout (arm 6, select on A, certify on B with 114 tasks at 0 bits): structured 3 of 9 (L from -3.1 to +1.6), free text 0 of 9.
* Mixture prior (arm 8; structured labels cost 5 bits): 7 of 9.
* Pooled seeds per model (split-kl on per-task means over 3 seeds at 4 bits, configuration resample/vis/3 for all three
  models): 0 of 3 (L = -0.04, -0.93, -1.45 points for 7B, 14B, 32B); split-kl is weaker than the exact McNemar bound here.
* Environment level (contests, 78 units): Chernoff-kl L between -0.33 and -0.30, betting between -0.10 and -0.07, although the
  mean per-contest difference is +0.04 to +0.08. Topic families (6 units): L about -0.9.

## Exploratory (not pre-specified)
* **Which knobs help.** Mean gain over 3 seeds (7B / 14B / 32B): resample/self/3 +7.3 / +5.8 / +4.7; resample/vis/3 +7.3 / +5.7 /
  +4.7; repair/vis/3 +2.7 / +3.8 / +4.1; repair/self/3 +2.1 / +2.7 / +3.0. As in v3, resampling beats repair, but the advantage
  shrinks with model size (4.6 points for 7B, 0.6 for 32B). For resampling, self-written tests add nothing over the
  problem-statement examples (same gain within 0.1 point) and cost 1.5-1.7 more calls per task (4.4-4.6 vs 2.6-3.1); for
  repair they lower the gain by 0.6-1.1 points. Every configuration
  triggered only by the problem-statement examples had n01 = 0 in every run; self-written tests caused at most 2 losses.
* **Selection agrees with v3 in kind:** 8 of 9 runs select resampling with 3 extra attempts (v3: resample/self/3 in 6 of 6).
* **Cost.** The selected configuration made 2.6-4.7 calls per task (mean) against 1 for the default, and at most k* = 4 or 5.
* **Majority vote alone** (cm_k* vs the default, exploratory arm 9c, 0 bits) gains -0.9 to +4.3 points and certifies in 3 of 9;
  the pass@5 oracle is 25-36% against 16-30% for one sample. At the mean number of calls instead of the maximum (arm 9b), the
  selected configuration certifies over majority vote in 3 of 9 runs, but a different set (7B s0, 14B s2, 32B s0; only 32B s0
  certifies under both), because majority vote does not improve monotonically in k; the compute-matched verdict is fragile.
  Matching is by number of calls, not tokens, and the selected configurations use the public examples' expected outputs,
  which majority vote does not.
* **Break-even budgets:** the arm-2 configuration stays certified up to 2.7-15.7 bits per run (v3: 20-49).
* **Free text.** The 36 proposals of Qwen2.5-32B-Instruct are short variations of the default instruction ("handle edge cases
  and large inputs ..."). They cost 50-308 bits under the 7B prior and changed success by -7.3 to +0.9 points (33 of 36
  negative). Priced by the proposer itself (Qwen2.5-32B-Instruct) they cost 16-157 bits (with the knob menu in the 7B prior's
  context, 106-343 bits), but with no gain there is nothing to certify at any price.
* **Difficulty.** The fresh problems are much harder for these agents than HumanEval+/MBPP+ were for the v3 agents (default
  success 16-30% vs 50-66%), so the same knob space finds smaller gains on fewer search tasks (234 vs 372).

## Run log and incidents
1. **Pre-freeze pilot attempts** (non-pool pilot problems only). Job 485470 failed because the vLLM server could not JIT-compile
   its FlashInfer sampler (no CUDA toolkit on the node) and wrote compile caches to a full home directory; fixed in
   `slurm/v4.sbatch` (PyTorch sampler, caches on scratch). Job 485488 then failed in the evaluator: worker threads built the
   lazily loaded task table concurrently (`KeyError`); fixed with a lock in `harness/evaluator4.py`. The pilot jobs 485500,
   485533 and 485558 (7B, 14B, 32B) then ran cleanly. All of this happened before the freeze, so the frozen hashes cover the
   fixed code.
2. **Pre-freeze dry run** of the complete pipeline (runs coder-7b_s0 and coder-32b_s0 on the 20 non-pool pilot problems, in a
   separate directory and cache). It found no bug requiring a change. Disclosed in the pre-registration.
3. **Appended price file.** `data/lm_bits_v4.jsonl` is hashed at the freeze with the 48 outcome-blind structured prices; the
   runner appends the free-text prices of each run (108 rows) to the same file, so its whole-file hash no longer matches. The
   first 48 lines still hash to the frozen value (verified after the runs).
4. **Reproduction.** `run_analysis4.py` re-run on a second machine from the copied episode files, with different library
   versions (pandas 3.0, Python 3.14), reproduced `endpoints_v4.json`, `compute_matched_v4.csv` and `pooled_seed_v4.csv`
   byte-for-byte and every number in the other result files to within 2e-16.
5. **Figure layout (post hoc, presentation only).** In the figures of the frozen `make_figures4.py` two legends overlap data
   points. `harness/make_figures4_paper.py` (written after the runs) differs only in legend placement and output names
   (`figures/*_paper.pdf`, used in the paper); the frozen script's output is kept.
6. Compute: about 11.8 GPU-hours for the 9 runs (7B about 31 min, 14B 55 min, 32B 2 h 28 min per run), plus about 30 GPU-minutes
   of pilots, dry run and pricing.

## Files
`data/episodes_v4_<run>.jsonl` (all episodes with programs), `results/episodes_v4.parquet` (same without programs),
`data/freetext_scaffolds_v4_<run>.jsonl`, `data/lm_bits_v4.jsonl`, `results/selections_v4.jsonl` (timestamped selections),
`results/certification_results_v4.csv`, `per_hypothesis_v4.csv`, `fresh_validation_v4.csv`, `env_level_v4.csv`,
`compute_matched_v4.csv`, `pooled_seed_v4.csv`, `endpoints_v4.json`, `table_v4.tex`, `table_v4_main.tex`,
`figures/fig_v4_bitprice.pdf`, `figures/fig_v4_fresh.pdf`, `logs/` (scrubbed job logs). Hidden tests are not distributed;
`harness/prep4.py` regenerates them from the public LiveCodeBench files (hashes in `prereg/hashes_v4.txt`).
