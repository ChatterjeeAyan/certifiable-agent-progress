# Pre-registration: certifiable scaffold search on HumanEval+ / MBPP+

Written and saved **before any agent call on a pool task** (2 Dec 2026). The only hosted-model calls made before this
file was frozen were plumbing checks on three hand-written pseudo-tasks that are not in the pool (PILOT/1-3) and
one-line model probes. No pool outcome has been observed.

## 1. Benchmark, pool, execution
* HumanEval+ v0.1.10 (164 tasks) and MBPP+ v0.2.0 (378 tasks), EvalPlus release JSONL
  (sha256 of .gz: 272720b9..., af43697e...). HumanEval/32 is excluded because its canonical solution fails our
  evaluator (checked with canonical code only). **Pool: N = 541 tasks.**
* Outcome x in {0,1}: pass on the EvalPlus base tests AND plus tests (EvalPlus `untrusted_check`, fast_check,
  per-input limit max(1 s, 4 x canonical time)). Each program runs in a forked child with network calls disabled
  (socket connect/bind/getaddrinfo patched before fork), EvalPlus reliability_guard, swallowed I/O and timeouts.
  On macOS the RLIMIT_AS memory cap is best effort (patched to not raise).
* Visible tests (the only feedback the repair loop may use): MBPP+ the assert(s) shown in the prompt; HumanEval+
  doctest pairs and single-line `f(args) <sep> literal` examples parsed from the docstring, kept only if the
  canonical solution passes them (parser sanity check). 497/541 tasks have >= 1 visible test (711 tests). For tasks
  without visible tests the repair check is only "the program executes and defines the entry point".

## 2. Environments (problem families), fixed before outcomes
* **Topic families (primary env-level estimand, n = 13):** source (HumanEval/MBPP) x first-matching keyword class in
  the ordered list geometry, bits, string, tuple, dict, order, number, list (regexes in `harness/prep.py`) applied to
  the problem description; cells with < 8 tasks merged into `<source>/misc`.
* **Fine families (secondary, n = 48):** TF-IDF + spherical k-means (k = 48, 20 restarts, seed 0) on descriptions.
* **Task holdout split:** within each topic family, tasks sorted by sha256(task_id), alternately A/B (273 A / 268 B).
* **Environment holdout split:** fine families sorted by sha256(family id), alternately A_env/B_env.

## 3. Agents
* Hosted models, resolved at runtime by the rule: for each family in (haiku, sonnet, opus), the first id in
  `host.list_models()` order that accepts `temperature` with thinking disabled. Resolved on 2 Dec 2026 to
  claude-haiku-4-5-20251001 (small), claude-sonnet-4-6 (medium), claude-opus-4-6 (large).
* Sampling temperature 0.8 for agent calls (1.0 for scaffold proposals), thinking disabled, max_tokens 3000.
* **Seeds:** 3 independent replicates (seed 0, 1, 2) per model: every call is a fresh sample; the whole pipeline
  (including the free-text proposals) is re-run per seed.

## 4. Hypothesis spaces and priors
### 4a. Structured knob space (K = 12), uniform prior, b = log2 12 = 3.585 bits
reason in {0,1} (brief step-by-step reasoning on algorithm and edge cases before the code, same call) x
shots in {0,2} (two hand-written worked examples disjoint from both benchmarks) x
repair in {0,1,2} (rounds of repair triggered only when the visible tests fail; the model sees the failing visible
tests and the observed value). Configurations with different repair depth share the same initial sample (nested
trajectories, common random numbers). **Default h0 = (reason 0, shots 0, repair 0)**, one call. Texts in `harness/agent.py`.

### 4b. Free-text scaffold search, LLM-likelihood prior
* Proposer = the same hosted model as the agent. Round 1: 3 distinct proposals from META_PROMPT (`agent.py`).
  Round 2: 3 more, given the default and round-1 texts with their pass rates on **split A tasks only** (seed-specific).
  Each free-text scaffold replaces the instruction text and runs with the default mechanics (one call, no repair).
* Prior: b(h) = -log2 p_LM(text + end-of-turn | system prompt, META_PROMPT) under Qwen2.5-7B-Instruct Q4_0
  (llama.cpp, CPU, exact teacher forcing). The conditioning context is the round-1 meta-prompt for ALL proposals,
  so the prior does not depend on data. Robustness: Qwen2.5-3B-Instruct Q4_0.
* Pre-computed now (outcome-blind): under the same LM prior the default text costs 39.4 bits and the 11 non-default
  structured configurations, rendered as text (`structured_config_as_text`), cost 237-1041 bits (7B; 3B: 210-1091).
  File `data/structured_bits_7b.jsonl`.

### 4c. Mixture prior (secondary)
pi = 1/2 uniform over the 12 structured configurations + 1/2 LM prior over free text:
structured cost log2 24 = 4.585 bits, free text b(h) + 1 bits.

## 5. Certificates (delta = 0.05, one-sided), per model x seed run
* Task-level paired gain vs h0 (primary): exact discordant-pair certificate (paper Prop. 5):
  L = CP-(n10, N, a/2) - CP+(n01, N, a/2) with a = delta * pi(h). Secondary: split-kl (McNemar-type) and the
  Chernoff-kl bound on (1+D)/2.
* Task-level success: Clopper-Pearson at level delta * pi(h).
* Environment-level paired gain: per-family mean differences D_j in [-1,1]; Chernoff-kl on (1+D)/2
  (paper Thm. paired(b)) and the predictable plug-in betting bound (200 random orderings, averaged final capital,
  grid 0.001); n = 13 topic families (primary), n = 48 fine families (secondary).
* Pooled-seed secondary analysis: per-task outcome = mean over the 3 seeds; kl / split-kl bounds on [-1,1] differences.

## 6. Selection rules (arms)
1. **Fixed default** h0: certified success at b = 0 (gain 0 by definition).
2. **Structured, certification-aware**: h = argmax over the 12 configurations of the certified gain at b = 3.585.
3. **Structured, empirical-best**: argmax empirical gain, certified at b = 3.585.
4. **Free-text, empirical-best**: argmax empirical success among the 6 proposals, certified at its b(h).
5. **Free-text, certification-aware**: argmax certified gain at each proposal's b(h).
6. **Holdout 50/50**: select (empirical gain, among structured; separately among free text) on split A, certify on
   split B at b = 0. Env-level holdout uses the fine-family split.
7. **Same configuration, LM prior**: the arm-2 configuration certified at its LM-prior price (4b), to isolate the prior.

## 7. Primary endpoint and success criterion
Count of the 9 model x seed runs in which arm 2 yields a certified task-level gain L > 0, versus arms 4/5.
A "positive result" is declared if arm 2 certifies L > 0 in at least 5 of 9 runs and arm 5 in fewer runs.
Environment-level certification is reported regardless of outcome; we expect it to be hard at n = 13 (paper Prop. 1:
no top-monotone certificate certifies an env-level gain once b > n - log2(1/delta) = 8.68 bits).

## 8. Budget
Planned hosted calls: 541 tasks x 9 runs x (4 base trajectories + repair calls + 6 free-text scaffolds) + proposals
~ 50k (cap 60k). Every call cached (`cache/llm_cache.jsonl`). If a budget or rate ceiling binds, the run order is:
structured arm for all models/seeds first, then free-text round 1, then round 2; any shortfall will be declared.

## 9. Code hashes at freeze (sha256)
agent.py 33d52b5f..., evaluator.py fcea76ca..., lm_prior.py bc61af3a..., prep.py e566664c..., runner.py 01691792...,
data/tasks.json ca383f88..., vendored evalplus patches: eval/utils.py fbab8eb8..., data/__init__.py 1e074a13...
