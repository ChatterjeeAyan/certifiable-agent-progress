# Local agent experiment: Occam certificates vs. holdout for LLM-proposed agent scaffolds (ALFWorld)

All numbers below come from `results/*.csv`, which `harness/certify.py` computes from `data/episodes.jsonl` and `data/scaffolds.jsonl`. The confidence level is delta = 0.05 throughout, and every bound is a one-sided 95% lower bound.

## Setup (what actually ran)
* **Compute:** CPU only, using llama.cpp (llama-cpp-python 0.3.38 with Accelerate and KleidiAI SME2) on the 18 cores of the M5 Max. The agent sandbox blocks Metal, so MLX/GPU could not run (see `SETUP_NOTES.md`).
* **Model:** Qwen2.5-7B-Instruct, Q4_0 GGUF. The same model served as agent, proposer and reference LM. The agent used greedy decoding; proposals were sampled by ancestral sampling at temperature 1.
* **Benchmark:** ALFWorld (TextWorld-PDDL), 324 tasks drawn from the train split: all 108 scenes × 3 games per scene, sampled at random. Clusters are scenes. The agent is a ReAct-style loop with at most 40 commands.
* **Scaffolds (K = 12), all evaluated on all 324 tasks, for 3,888 episodes in total:**
  - `h000_baseline`: a minimal scaffold ("Complete the task", no reasoning, no examples). Fixed in advance.
  - `h001_human`: a human-written ReAct strategy with 2 demonstrations. Fixed in advance.
  - `h002`–`h007`: round 1. Six LLM proposals sampled from a fixed meta-prompt, before any evaluation.
  - `h008`–`h011`: round 2. Four LLM proposals sampled from the meta-prompt plus success-rate feedback. The feedback used only the **dev** subset (77 tasks in A-task ∩ A-scene).
* **Description length.** b(h) = −log2 p_LM(scaffold text + end token | fixed round-0 meta-prompt). It ranges from 95 bits (baseline, 20 tokens) through 110–273 bits (round 1) and 272–336 bits (round 2) to 406 bits (human). Under the feedback prompt, the sampling log-probabilities of the round-2 scaffolds are much smaller: 19–154 bits.
* **Bounds.** Success uses kl-inverse Occam with c = (b ln2 + ln(2√n/δ))/n. Gains use the split-kl (McNemar-type) paired bound, which bounds E[d⁺] from below and E[d⁻] from above, each at δ/2 with the same b. The affine kl-inverse on (d+1)/2 and the empirical-Bernstein bound are reported as comparison columns. At cluster level, n = 108 scene means.

## Empirical success (task level, n = 324; 3 tasks per scene, so cluster means average to the same value)
| scaffold | b (bits) | success | 95% LB if fixed in advance | 95% LB with LLM prior |
|---|---|---|---|---|
| h000_baseline | 95.3 | 0.259 | 0.178 | 0.054 |
| h001_human | 405.8 | 0.466 | 0.367 | 0.035 |
| h006_r1 (best round 1) | 272.8 | 0.448 | 0.350 | 0.060 |
| h009_r2 (best overall) | 314.8 | 0.500 | 0.400 | 0.067 |
Full table: `per_scaffold.csv`, `scaffold_episode_stats.csv`. Round-1 proposals were mostly worse than the baseline (0.037–0.281). Round 2, which used feedback, gave 0.426–0.500.

## Certified gain over the minimal baseline (empirical best gain = +0.241)
| method (valid unless noted) | selected | bits charged | task-level certified gain | cluster-level certified gain |
|---|---|---|---|---|
| no selection penalty (**invalid**) | h009_r2 | 0 | +0.075 | −0.012 |
| uniform prior over all K = 12 (**invalid**: the list is adaptive) | h009_r2 | 3.58 | +0.048 | −0.057 |
| LLM-likelihood prior, empirical best | h009_r2 | 314.8 | −0.633 | −0.909 |
| LLM-likelihood prior, bound-maximizing | h009_r2 / h000 | 314.8 / 95.3 | −0.633 | −0.490 |
| uniform prior over the pre-declared list (8 scaffolds) | h001_human | 3.00 | **+0.022** | −0.080 |
| sample-index prior π(i) = 1/(i(i+1)) | h001_human | 2.58 | **+0.025** | −0.075 |
| mixture ½ LLM-likelihood + ½ index | h001_human | 3.58 | **+0.018** | −0.087 |
| search on dev, uniform-K certificate on the remaining 247 tasks / 54 scenes | h006_r1 / h009_r2 | 3.58 | −0.070 | −0.154 |
| 50/50 holdout (select on A, certify on B: 170 tasks / 54 scenes) | h009_r2 | 0 | −0.017 | −0.091 |
| reference: human scaffold, fixed in advance | h001_human | 0 | +0.045 | −0.043 |
Full table, including empirical-Bernstein and affine-kl columns: `certification_results.csv`.

## Findings
1. **The LLM-likelihood prior is vacuous at this scale.** Scaffolds written as natural-language strategy text cost 110–406 bits. With N = 324, the best certified success under this prior is 0.067, against an empirical 0.500. Every certified gain under the LLM prior is below −0.48. The bound-maximizing choice cannot help, because no candidate is short enough.
2. **Only coarse priors certify a gain, and only at task level.** Three priors give small but valid positive task-level certified gains of +0.018 to +0.025: uniform over a list fixed before data, sample-index, and the mixture. In all three, the scaffold certified is the human one, not a searched one. The best scaffold found by search (h009_r2, from round 2) would need b ≤ 11.1 bits to certify a positive gain at task level (`bit_budget_for_positive_gain.csv`). It costs 315 bits under the LLM prior.
3. **Holdout and Occam-uniform are close at N = 324.** The 50/50 holdout certifies success 0.350 (vs. 0.353 for the uniform pre-declared list), but its gain certificate is negative (−0.017), because only 170 tasks remain. The sub-sampling curve (`fig3`, `certificate_vs_budget_subsampling.csv`, 200 scene resamples) shows the uniform-list certificate above the holdout certificate at every budget from 36 to 324 tasks. The gap narrows from 0.05 to 0.003. The LLM-prior bound-maximizing certificate stays below 0.07 throughout.
4. **No cluster-level (new-scene) gain is certifiable by any method,** including the human scaffold fixed in advance (−0.043). With n = 108 scenes, a +0.2 empirical gain is not enough.
5. **Adaptive search improved the empirical result but not the certifiable one.** Round 2 lifted the best success from 0.448 to 0.500. However, the paired difference h009_r2 − h001_human is +0.034, with a lower bound of −0.129 even if h009 had been fixed in advance. The search therefore yields no certifiable improvement over the human scaffold.
6. **A data-conditioned prior is cheaper but still too expensive.** We conditioned the LLM prior on the dev feedback (π = ½ uniform over the 8 pre-declared + ½ p_LM(· | feedback prompt)) and certified on the 247 non-dev tasks (`dev_conditioned_prior_on_rest.csv`). Round-2 scaffolds then cost 20–155 bits, but the best certified gain is still negative: −0.009 for the human scaffold and −0.172 for h008_r2.

## Caveats
* The experiment is a single 7B model on CPU, with one seed and greedy decoding. Batched CPU decoding is not guaranteed to be bit-for-bit deterministic across batch compositions.
* The task pool is a two-stage sample: scenes from the ALFWorld train split, then 3 games per scene. "Fresh task" therefore means a fresh game from these 108 scenes. The cluster-level estimand refers to the train-scene distribution, not to unseen ALFWorld scenes.
* 144 episodes were run before an engine change (unified to per-sequence KV cache). The change affects speed only; decoding logic is unchanged. 21 logged episodes on tasks outside the reduced pool are excluded.
* The uniform prior over all K is reported only as an invalid reference, because the round-2 candidates depend on dev data.
