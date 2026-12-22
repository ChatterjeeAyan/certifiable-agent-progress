# Pre-registration v4: certifiable scaffold search with larger open agents, fresh tasks and a compute-matched control

Written and frozen **before any v4 agent call on a pool task**. Freeze time and sha256 hashes of the code, task list and
data are in `hashes_v4.txt`. Before the freeze the only v4 model calls were: (i) a plumbing and timing pilot on 20
LiveCodeBench problems that are **not in the pool** (release-v4 file, contest dates 2024-08-04 to 2024-09-28; tag seed 99;
outcomes on those 20 problems were seen); (ii) a full-pipeline dry run of runs coder-7b_s0 and coder-32b_s0 on the same 20
non-pool problems (relabelled 7 A / 7 B / 6 sealed), including proposer calls, pricing, certification, tables and figures,
in a separate working directory whose cache is not read by the main runs (outcomes on those 20 problems were seen; no
setting was changed in response to them); (iii) outcome-blind LM-prior pricing of the 16 structured configurations
(Sec. 4a). **No v4 pool outcome has been observed.**

## 0. What v4 changes relative to v3, and why
| Reviewer objection to v3 | v4 change |
|---|---|
| Agents were 1.5B/3B 4-bit models on CPU | Qwen2.5-Coder-**7B, 14B, 32B**-Instruct, bf16, vLLM on one A100-80GB; 3 seeds each (9 runs) |
| The task pool (HumanEval+/MBPP+) was reused from v2, and the knob space was designed after seeing v2 | **Fresh pool** never used in this project: LiveCodeBench problems released after the agents (Sec. 2). The knob space is the v3 space, **unchanged**, so the hypothesis space is fixed before any v4 outcome |
| Gains were not compute-matched (about 4 calls vs 1) | **Compute-matched control** (Sec. 6, arm 9): the default scaffold with as many calls per task as the selected configuration can make, aggregated by execution-based majority vote |

## 1. Backend
* One NVIDIA A100-SXM4-80GB per job (Slurm), vLLM OpenAI-compatible server (GPU_RUNS.md option B), one model at a time,
  bf16, max model length 16,384 tokens, prefix caching. Request keys and cache format are those of v3 (`runner.py`), so
  every stage is resumable. Per-request sampling seed = first 32 bits of sha256(request key) (as in v3's llama.cpp engine);
  vLLM batching makes generation reproducible only up to floating-point non-associativity.
* No hosted model is used. The free-text proposer is an open-weight model on the same GPU (Sec. 4b).

## 2. Pool, outcome, splits (outcome-blind; `harness/prep4.py`)
* **Pool:** all problems of LiveCodeBench `code_generation_lite` releases v5 and v6 (files `test5.jsonl`, `test6.jsonl`)
  with contest date **>= 2024-10-01**, i.e. after the public release of Qwen2.5-Coder-Instruct (Sept 2024) and of the
  release-v4 cut-off: **N = 339** problems (AtCoder 214 stdin programs, LeetCode 125 `class Solution` methods;
  contest dates 2024-10-05 to 2025-04-06), from 78 contests. None was used in v2 or v3.
  All difficulties are kept (no outcome-based filtering). Problem files are hashed in `data/tasks_v4_manifest.json`.
* **Outcome** x in {0,1}: the program passes **all** public and private tests of the problem under the LiveCodeBench
  grading rules (`harness/evaluator4.py`: stdin line/Decimal comparison; functional calls with tuple->list; LCB import
  header; 6 s CPU per test; sandboxed).
* **Families:** topic families = platform x difficulty (6); fine families = contests (78), the environment unit for S5.
* **FRESH (sealed) split:** within each topic family, tasks sorted by sha256("v4fresh|" + task_id); positions i mod 10 in
  {0,3,6} are FRESH. **SEARCH = 234, FRESH = 105.** FRESH tasks are not run until the run's selections have been
  computed from SEARCH data and appended to `results/selections_v4.jsonl` with a timestamp.
* **Holdout 50/50 inside SEARCH:** within topic family, sha256("v4ab|" + task_id) order, alternating A/B: 120 A / 114 B.

## 3. Agents and decoding (unchanged from v3 except backend and precision)
* Qwen2.5-Coder-7B-Instruct, Qwen2.5-Coder-14B-Instruct, Qwen2.5-Coder-32B-Instruct (official bf16 weights), Qwen ChatML
  with the default system prompt. Agent temperature 0.8, top-k 100, max_tokens 1,024 (self-test call 512).
* **Seeds 0, 1, 2.** Seed s enters every request tag (`v4|seed{s}|...`).
* **Run order:** (7B, s0), (14B, s0), (32B, s0), (7B, s1), (14B, s1), (32B, s1), (7B, s2), (14B, s2), (32B, s2).

## 4. Hypothesis spaces and priors
### 4a. Structured knob space: v3's, unchanged; K = 16, uniform prior, **b = 4 bits**
`agent3.py` is copied byte-identically from v3 (same sha256) and imported by `agent4.py`: mode {repair, resample} x tests
{vis, self} x extra attempts {0,1,2,3}; stop at the first attempt that passes every trigger test; return the attempt with
the largest (visible passed, self passed) score, ties to the earliest; shared first sample; default h0 = repair/vis/0.
Task-format adaptations only (`agent4.py`): "vis" = the problem's public example tests; self-written tests are up to 5
input/output pairs (stdin problems) or `assert Solution().f(...) == v` statements (functional problems), written in one
separate call before any solution is seen, parsed, never checked against a reference; feedback messages use v3's
`repair_message` with LCB-style test descriptions. Default instruction: "Solve the following programming problem in
Python 3. Respond with the complete solution in a single ```python code block.", followed by the problem and a fixed
format block (stdin, or the starter code).
Outcome-blind LM prices of the 16 configurations rendered as text (`agent4.config_as_text`) under the primary prior:
(bits; `data/lm_bits_v4.jsonl`, computed 2026-12-07 07:25-07:27 UTC before any pool call; the 4 configurations with
0 extra attempts render as the same default text). These prices are used by arms 7, 7b and 7c only.

| Configuration | 7B, META_PROMPT (primary) | 32B, META_PROMPT (arm 7b) | 7B, + knob menu (arm 7c) |
|---|---:|---:|---:|
| repair/vis/0, repair/self/0, resample/vis/0, resample/self/0 (default text) | 45.8 | 71.3 | 35.6 |
| repair/vis/1 | 353.1 | 305.9 | 136.8 |
| repair/vis/2 | 336.4 | 300.7 | 136.3 |
| repair/vis/3 | 338.5 | 300.5 | 136.4 |
| repair/self/1 | 448.4 | 441.8 | 250.0 |
| repair/self/2 | 437.7 | 434.0 | 249.0 |
| repair/self/3 | 437.0 | 434.1 | 247.6 |
| resample/vis/1 | 375.5 | 327.2 | 136.3 |
| resample/vis/2 | 371.5 | 323.5 | 132.6 |
| resample/vis/3 | 372.3 | 325.4 | 134.4 |
| resample/self/1 | 478.1 | 463.0 | 256.8 |
| resample/self/2 | 472.4 | 460.5 | 248.5 |
| resample/self/3 | 470.0 | 463.4 | 249.7 |

Expectation (not an endpoint): at N = 234 search tasks, no configuration priced at 130 bits or more certifies a gain, so
arm 7 (and 7b, 7c) certifies in 0 runs (S2).

### 4b. Free-text scaffold search (open-weight proposer, LM prior)
* **Proposer:** Qwen2.5-32B-Instruct (bf16, same server stack), temperature 1.0, max_tokens 600. v3 used a hosted model;
  none is used here. Round 1: 2 distinct valid proposals from the v4 META_PROMPT (`agent4.META_PROMPT`, outcome-blind);
  round 2: 2 more, given the default and round-1 texts with their pass rates on this run's SEARCH split-A tasks. 4
  proposals per run, each run separately. Each runs with the default mechanics (one call) on SEARCH tasks.
* **Prior:** b(h) = -log2 p_LM(text + <|im_end|> | Qwen system prompt, META_PROMPT) under **Qwen2.5-7B-Instruct** (bf16,
  teacher forcing, `lm_prior_menu/harness/lm_score.py`). Robustness: Qwen2.5-32B-Instruct (which is also the proposer).
  Exploratory: 7B with the knob menu described in the context (`agent4.MENU_DESCRIBED`; cf. study G1).

### 4c. Mixture prior (secondary)
1/2 uniform over the 16 structured labels + 1/2 LM prior over free text: structured 5 bits, free text b(h) + 1 bits.

## 5. Certificates (delta = 0.05, one-sided; per run; SEARCH tasks)
* **PRIMARY:** exact conditional McNemar magnitude bound (`certs.mcnemar_gain_lower`, byte-identical to v3) on the paired
  task-level gain of h over h0 at level a = delta 2^-b(h). With n01 = 0 it is positive iff n10 >= 10 at b = 4.
* Secondary: exact discordant-pair, split-kl; Clopper-Pearson success LCB at delta 2^-b(h); environment level over
  contests (Chernoff-kl on (1+D)/2, primary env certificate; predictable plug-in betting, secondary); pooled seeds per
  model (split-kl on per-task means over 3 seeds at b = 4).

## 6. Arms (per run; selection on SEARCH only; `harness/certify4.py::select_run`, identical rules to v3)
1. Fixed default h0, b = 0.
2. **Structured, certification-aware (PRIMARY ARM):** argmax McNemar LB at b = 4 over the 16 labels (ties: label order).
3. Structured, empirical best, certified at b = 4.
4. Free text, empirical best, certified at its b(h).
5. Free text, certification-aware.
6. Holdout 50/50: select on A by empirical success (structured; separately free text), certify on B at b = 0.
7. Same configuration as arm 2 at its LM price (7B prior); 7b: 32B prior; 7c (exploratory): 7B menu-conditioned.
8. Mixture prior, certification-aware (secondary).
9. **Compute-matched control (new).** For every task, N_CM = 5 independent samples of the default message are drawn (x0,
   shared with the structured tree, plus 4 draws tagged `cm|a1..a4`). The compute-matched default **cm_k** returns, among
   the first k samples, the program chosen by execution-based majority vote on the public test **inputs** only (expected
   outputs are never used; `agent4.mbr_exec`: group programs by their outputs, largest group wins, all-error signatures
   lose, ties to the earliest sample). **k\* = the arm-2 configuration's maximum number of agent calls per task**
   (rounds + 1, + 1 for the self-test call when tests = self and rounds > 0; capped at 5), which is at least its mean
   number of calls. k\* is a function of the selected configuration only, so no extra bits are charged. Arm 9 certifies the
   gain of the arm-2 configuration over cm_k\* with the primary McNemar bound at **b = 4**.

## 7. Endpoints
* **PRIMARY ENDPOINT:** number of the 9 runs in which arm 2 certifies L > 0 (McNemar, b = 4, delta = 0.05) on SEARCH.
  **Success iff >= 7 of 9.** Runs not completed count as not certified.
* Secondary endpoints:
  * S1 magnitude: median over the 9 runs of the arm-2 L (missing runs as failures) >= **2.0 pp**.
  * S2 prior contrast: arm 7 certifies in **0** runs, and arm 5 certifies in fewer runs than arm 2.
  * S3 fresh validation (as v3): success LCBs of arms 1-3 and gain LCBs of arms 2-3 compared with the FRESH estimate of the
    same quantity; coverage >= 95% and no strict violation (fresh one-sided 95% CP upper bound, or McNemar-type upper
    bound for gains, below the LB).
  * S4 holdout: arm 2 certifies in at least as many runs as arm 6 (structured).
  * S5 environment level: arm-2 configuration, Chernoff-kl at b = 4 over contests; expected to fail.
  * **S6 compute-matched:** number of the 9 runs in which arm 9 certifies L > 0. **No directional prediction is made.**
    A certified gain will be described as "compute-matched" only in runs where arm 9 certifies; the paper will report
    the count whatever it is. Also reported (secondary): the fresh-split gain of the arm-2 configuration over cm_k\*.
* Exploratory (labelled as such): per-knob effects; n10/n01 per configuration; cm_k for every k and the pass@k oracle;
  arm-2 configuration vs cm at the mean number of calls; break-even budgets; per-platform and per-difficulty results;
  token costs; menu-conditioned prices; agreement with v3.

## 8. Budget and cut rule
* Pilot (20 non-pool problems): one job per agent on one A100-80GB, default plus all 16 configurations and the 4
compute-matched draws per task, wall-clock 282 s (7B), 432 s (14B) and 688 s (32B) for 20 problems; 0 request errors,
0 context overflows; the default solved 5, 6 and 8 of 20. The 32B agent is slowest on long repair chains. Projected cost
of the 9 runs including proposals, pricing and the sealed split: about 22 GPU-hours on one GPU, well inside the deadline
below.
* All 9 runs are planned to complete by **2026-12-31 23:59 UTC**. After each completed run the remaining time is projected
  from measured run times. If the remaining runs cannot finish by then, they use a deterministic subsample of SEARCH:
  within each topic family the first ceil(f x n_family) tasks in sha256("v4cut|" + task_id) order, with f the largest of
  {0.8, 0.6} that fits; FRESH is never cut. Any cut is reported with its magnitude. A run interrupted by hardware or
  scheduler failure is resumed from cache (all generations and evaluations are cached), not re-drawn.

## 9. Disclosures
* This pre-registration, the harness and the pool were prepared by an AI research assistant (the same system as for v3),
  on 7 Dec 2026. The agents' training-data cut-off is not documented by their developers; the date filter is the
  conservative choice available, and contamination is not otherwise controlled.
* LiveCodeBench release v6 is the latest release of `code_generation_lite` available (last modified June 2025); problems
  from late 2025-2026 with hidden tests were not available from the official source.
* Hashes of all code and data at freeze: `hashes_v4.txt`.
