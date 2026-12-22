# Pre-registration v3: replication of certifiable scaffold search on HumanEval+ / MBPP+

Written and frozen **before any v3 agent call on a pool task** (2 Dec 2026, about 21:50 EST = 3 Dec 2026 02:50 UTC).
Before the freeze, the only v3 model calls were (i) a plumbing pilot on three hand-written pseudo-tasks that are not in
the pool (PILOT/1-3; Coder-1.5B, tags `pilot0-3`), (ii) one hosted plumbing call of the proposer on the outcome-blind
round-1 meta-prompt (output discarded), and (iii) LM-prior pricing of the 16 structured configurations (outcome-blind).
**No v3 pool outcome has been observed.**

**Disclosure.** The same 541-task pool was used in the v2 study (pre-registration 1093cae8, Amendment 1 cb3844d2,
results summary ded756ab). The v3 knob space was designed after seeing the v2 aggregate results (visible-test repair
helped by +1.5 to +3.0 pp with almost no losses; free text always hurt). Coder-1.5B and Coder-3B seed 0 outcomes from v2
were seen. v3 uses new sampling tags (`v3|seed{s}|...`), so every v3 sample is a new draw. The fresh split below is
"sealed" with respect to the v3 search, not with respect to the v2 study.

## 0. What v3 fixes relative to v2
| v2 weakness | v3 change |
|---|---|
| Primary endpoint missed (1/5); exact McNemar chosen post hoc | **Exact conditional McNemar is the primary certificate**, frozen here; explicit threshold (Sec. 7) |
| Tiny models, single seeds for 1.5B / 3B | 2 models (Coder-1.5B, Coder-3B) x **3 seeds** each = 6 runs |
| Weak free-text proposer (the 0.5-3B agent itself) | **Hosted frontier model as proposer** (Sec. 4b), priced under the same local LM prior as v2 |
| Certified gains <= 0.46 pp | Richer structured space aimed at larger monotone gains (resampling, self-written tests, up to 3 extra attempts) |
| No validation on unseen tasks | **Sealed fresh split** (169 tasks, 31%), used only to check certified lower bounds |

## 1. Backend decision (Step 1 probe, 2 Dec 2026 21:2x EST)
* `host.list_models()` returned 14 hosted ids. A single call succeeded (3,498 input tokens of which ~3.5k is the host
  system floor).
* Batch probe in an isolated kernel: 600 minimal calls (2,103,600 tokens) succeeded; the next batch failed with
  "host.llm() per-frame token ceiling (2.0M) reached". A repeat in a second isolated kernel reproduced the same message
  at the same total. **The ceiling is still 2.0M tokens per kernel, not raised.**
* The plan needs ~30k agent calls per model x 3 seeds x 2 models; at ~3.5-5k tokens per call (system floor) this is
  > 100M tokens. **Decision: local agents** (Sec. 3). Hosted calls are used **only for the free-text proposer**
  (<= 4 accepted proposals per run, about 24-40 calls in total, ~5k tokens each, well inside one kernel's cap).
* **7B agent not run.** Measured v2 CPU throughput was ~2.0 s/call (Coder-1.5B) and ~2.9-4.8 s/call (Coder-3B) at 32
  concurrent sequences; a 7B agent would be >= 2x slower than 3B (~13-15 h per run), so 3 seeds of 7B do not fit the
  30 h budget. Seeds were prioritised over model size, as instructed.

## 2. Pool, outcome, splits (outcome-blind)
* Pool unchanged from v2: HumanEval+ v0.1.10 (163 tasks; HumanEval/32 excluded) + MBPP+ v0.2.0 (378), **N = 541**.
  Outcome x in {0,1}: EvalPlus base AND plus tests pass (`harness/evaluator.py`, unchanged since v2).
* **Fresh (sealed) split:** within each topic family, tasks sorted by sha256("v3fresh|" + task_id); positions
  i mod 10 in {0,3,6} are FRESH (`agent3.assign_v3_splits`). **SEARCH = 372 tasks** (260 MBPP+, 112 HumanEval+),
  **FRESH = 169 tasks** (118 MBPP+, 51 HumanEval+). FRESH tasks are not run until the run's selections have been
  computed from SEARCH data and appended to `results/selections_v3.jsonl` with a timestamp.
* Holdout 50/50 inside SEARCH: the v2 A/B label (alternating within topic family by sha256(task_id)): 191 A / 181 B.
* Families: v2 topic families (13) and fine families (48), restricted to SEARCH tasks for env-level certificates.

## 3. Agents
* Qwen2.5-Coder-1.5B-Instruct and Qwen2.5-Coder-3B-Instruct, official q4_0 GGUF (sha256 aa8353e0..., 282085f0...),
  llama.cpp CPU (`harness/local_engine.py`, unchanged from v2): Qwen ChatML with default system prompt, 32 concurrent
  sequences, 16 threads, top-k 100 -> temperature 0.8 -> categorical, RNG seeded by sha256(request key),
  max_tokens 1024 (self-test call: 512), context 4096 per sequence.
* **Seeds 0, 1, 2 per model.** Seed s enters every request tag (`v3|seed{s}|...`), so replicates are independent draws.
* **Run order:** (1.5B, s0), (3B, s0), (1.5B, s1), (3B, s1), (1.5B, s2), (3B, s2).

## 4. Hypothesis spaces and priors
### 4a. Structured knob space, K = 16, uniform prior, **b = log2 16 = 4 bits** (`harness/agent3.py`)
* `mode` in {repair, resample}: an extra attempt either continues the conversation with the failing tests
  (repair) or draws a fresh independent sample of the default first message (resample).
* `tests` in {vis, self}: the trigger/feedback tests. vis = **all** example tests in the problem statement (711 tests
  over 497 tasks; repair messages now list up to 6 failing tests instead of 4). self = vis + up to 5 assert tests that
  the model writes from the problem statement alone, in one separate call made before any solution is seen
  (`SELFTEST_INSTRUCTION`); parsed, never checked against a reference.
* `rounds` in {0,1,2,3}: maximum number of extra attempts.
* Semantics: attempt 0 is the default sample x0, shared by all 16 configurations (common random numbers). The loop stops
  at the first attempt that passes every trigger test. The returned program is the attempt with the largest score
  (number of visible tests passed, then number of self tests passed [self only]); ties go to the earliest attempt.
  Configurations with rounds = 0 are therefore the default system (4 of 16 labels; kept so that the prior is a product
  of uniform knob priors; every configuration is charged 4 bits).
* **Default h0 = (repair, vis, 0)**: one call with the v2 default instruction.
* Implementation shares samples: one resample chain per task (generated while not accepted under the stricter
  self criterion) serves both resample_vis and resample_self; repair chains are separate for vis and self feedback.
* Outcome-blind prices of the same configurations rendered as text (`agent3.config_as_text`) under the v2 LM prior
  (Qwen2.5-7B-Instruct Q4_0, META_PROMPT context; `data/lm_bits_7b.jsonl`): default 39.9 bits; repair_vis
  343-360; repair_self 466-479; resample_vis 367-386; resample_self 483-493 bits (3B prior: 37.4; 378-548).

### 4b. Free-text scaffold search (hosted proposer, local LM prior)
* **Proposer:** the platform's reasoning-default hosted model, resolved at runtime by `host.reasoning_model()`
  (resolved on 2 Dec 2026 to a Sonnet-class model), temperature 1.0, thinking disabled, max_tokens 600.
* Round 1: **2** distinct valid proposals from the v2 META_PROMPT (outcome-blind). Round 2: 2 more, given the default and
  round-1 texts with their pass rates on SEARCH split-A tasks of the same run (`agent.feedback_meta_prompt`).
  Proposals are made separately for each of the 6 runs. 4 free-text scaffolds per run (v2 had 4). Each runs with the
  default mechanics (one call, no repair) on SEARCH tasks.
* **Prior (unchanged from v2):** b(h) = -log2 p_LM(text + end-of-turn | system, META_PROMPT) under Qwen2.5-7B-Instruct
  Q4_0 (CPU llama.cpp, teacher forcing); robustness: Qwen2.5-3B-Instruct. The proposer is not the prior, so the price
  does not depend on who wrote the text.

### 4c. Mixture prior (secondary)
1/2 uniform over the 16 structured labels + 1/2 LM prior over free text: structured 5 bits, free text b(h) + 1 bits.

## 5. Certificates (delta = 0.05, one-sided; per run; computed on SEARCH tasks)
* **PRIMARY: exact conditional McNemar magnitude bound** (`certs.mcnemar_gain_lower`) on the paired task-level gain
  g(h) = p10 - p01 of h over h0, at level a = delta 2^-b(h). With probability >= 1 - a: q = p10 + p01 lies in the
  Clopper-Pearson interval CP(n_d, N, a/2), and theta = p10/q >= CP-(n10, n_d, a/2) (exact, conditional on n_d). The
  bound is L = q_L (2 theta_L - 1) if theta_L > 1/2, else q_U (2 theta_L - 1). L > 0 iff the exact one-sided sign test at
  level a/2 rejects g <= 0.
  *Justification:* this certificate was observed in v2 (post hoc there) to certify 4 of 5 runs where the
  discordant-pair bound certified 1 of 5, because repair-type knobs produce one-sided discordance (n01 ~ 0). With
  n01 = 0 it is positive iff n10 >= ceil(b + log2(2/delta)) (v2 `min_clean_wins.csv`); at b = 4 that is **10 clean wins**.
  A Monte Carlo check in v2 gave violation rates <= a. It is now frozen as primary before any v3 outcome.
* Secondary task-level gain certificates: exact discordant-pair (v2 primary), split-kl.
* Task-level success: Clopper-Pearson lower bound at level delta 2^-b(h).
* Environment-level paired gain: per-family mean differences D_j in [-1,1] on SEARCH tasks; Chernoff-kl on (1+D)/2
  (primary env certificate) and predictable plug-in betting (secondary); 13 topic families (primary), 48 fine families.
* Pooled-seed secondary: per model, per-task mean outcome over the 3 seeds; split-kl on [-1,1] paired differences at
  b = 4 (selection by the same certification-aware rule on pooled data).

## 6. Arms (per run; selection on SEARCH only, frozen before FRESH is run)
1. **Fixed default** h0 at b = 0 (success LCB).
2. **Structured, certification-aware (PRIMARY ARM):** argmax over 16 labels of the McNemar LB at b = 4
   (ties: label order in `agent3.configs()`).
3. Structured, empirical-best: argmax SEARCH success; certified at b = 4.
4. Free text, empirical-best: argmax success among the 4 proposals; certified at its b(h).
5. Free text, certification-aware: argmax McNemar LB at each proposal's b(h).
6. **Holdout 50/50:** select by empirical success on split A (structured; separately free text); certify on split B at
   b = 0 with the same McNemar certificate.
7. **Same configuration, LM price:** the arm-2 configuration certified at its LM-prior price (Sec. 4a) -- isolates the
   prior from the mechanism.
Selection code: `harness/certify3.py::select_run` (hash below).

## 7. Endpoints
* **PRIMARY ENDPOINT:** number of the 6 runs in which arm 2 certifies L > 0 (McNemar, b = 4, delta = 0.05) on SEARCH.
  **Success iff >= 5 of 6.** Runs not completed count as not certified.
* Secondary endpoints (thresholds fixed now):
  * S1 magnitude: median over the 6 runs of the arm-2 certified lower bound L >= **2.0 pp**.
  * S2 prior contrast: arm 7 certifies in **0** runs, and arm 5 certifies in fewer runs than arm 2.
  * S3 fresh validation: for every run, for the success LCBs of arms 1, 2, 3 and the gain LCBs of arms 2, 3, the
    certified bound is compared with the FRESH-task point estimate of the same quantity (same model, seed and
    configuration; fresh gain is paired against the default on the same fresh tasks). Reported: coverage = fraction
    with LB <= fresh estimate; strict violations = fresh one-sided 95% CP upper bound (success) or McNemar-type upper
    bound (gain) below the LB. Hypothesis: coverage >= 95% and no strict violation.
  * S4 holdout: arm 2 certifies in at least as many runs as arm 6 (structured).
  * S5 environment level: arm-2 configuration, Chernoff-kl at b = 4 on 13 topic families; expected to fail
    (per-family differences live in [-1,1]; v2 found none).
* Exploratory (labelled as such): per-knob effects, n10/n01 by configuration, the clean-wins rule across all labels,
  self-test quality, mixture prior, token costs, fresh-task certificates.

## 8. Budget and cut rule
* Planned: ~6k local calls per run (SEARCH structured tree ~6 calls/task, free text 4 x 372, FRESH tree ~6
  calls/task + up to 3 selected free-text scaffolds), ~23 h of CPU in total; hosted proposer <= 40 calls.
* **Cut rule (tasks before seeds):** after each completed run the remaining time is projected from measured run times.
  If the 6 runs cannot finish within 28 h of this freeze, the remaining runs use a deterministic subsample of SEARCH:
  within each topic family, the first ceil(f x n_family) tasks in sha256("v3cut|" + task_id) order, with f the largest
  of {0.8, 0.6, 0.5} that fits; FRESH is never cut. Any cut is reported with its magnitude.

## 9. Code and data hashes at freeze (sha256)
agent.py 33d52b5f..., agent3.py de8038d5..., runner.py 9ae0530d..., runner3.py (N_PER_ROUND = 2) recorded in
`prereg/hashes_v3.txt`, certify3.py ef06f8b1..., certs.py bfb11d21..., lm_prior.py bc61af3a..., local_engine.py e6667a42...,
evaluator.py fcea76ca..., data/tasks.json ca383f88..., Qwen2.5-7B-Instruct-Q4_0.gguf b878c7e0..., Qwen2.5-3B-Instruct-Q4_0.gguf 415b8e11....
