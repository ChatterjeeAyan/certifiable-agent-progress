# Pre-registration G1: menu-conditioned LM prior (re-pricing of the v3 search)

Written and frozen on 7 Dec 2026 **before any text was scored under a menu-conditioned context** and before any of the
models below (other than the paper's Q4_0 7B prior) was used to price anything in this project. Hashes of the code,
items and contexts are in `hashes_g1.txt`.

**What is already known.** The v3 agent outcomes are known and published in the manuscript (Sec. 5.1): the selected
configuration resample/self/3 certifies at 4 bits in 6 of 6 runs and at its text price (483 bits under Qwen2.5-7B-Instruct
Q4_0, META_PROMPT context) in 0 of 6. Its largest certifiable budget is 20-49 bits per run. This study changes only the
*price*, not the outcomes, so it is a re-analysis. To keep it from being tuned to the known outcomes, the contexts, models,
scoring code and analysis are frozen here and are not changed after the first menu-conditioned score is seen.

## 1. Question
How much of the 4-bit vs 483-bit gap is due to the prior's framing (an LM that has not been told the menu of knobs) rather
than to the length of free text as such?

## 2. Texts (unchanged from v3; `data/items_g1.jsonl`)
* The 16 structured configurations rendered by `coding_v3_replication/harness/agent3.config_as_text` (13 distinct texts;
  the 4 configurations with 0 extra attempts all render as the default instruction). Ids `struct|<cid>`.
* The 24 hosted free-text proposals of v3 (`coding_v3_replication/results/freetext_scaffolds_v3.jsonl`). Ids `<run>|<hid>`.
These 40 ids are exactly the 40 ids priced in `coding_v3_replication/data/lm_bits_7b.jsonl`.

## 3. Conditions (the user message before the scaffold; `data/contexts_g1.json`)
* `uncond`: the v2/v3 META_PROMPT, exactly as in the paper.
* `menu` (**primary**): META_PROMPT followed by `MENU_DESCRIBED` (`harness/make_items_g1.py`): the three knobs and their
  values described in words (extra attempts 0-3; repair vs resample; problem-statement examples vs examples plus up to 5
  self-written asserts), without any of the rendered texts.
* `menu_verbatim` (bound): META_PROMPT followed by the 13 distinct rendered texts as numbered options and an instruction to
  copy one exactly. This is the most a prior that knows the menu verbatim can do; for a uniform choice it would cost about
  log2 13 = 3.7 bits per structured text.

## 4. Pricing models and scorer
Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Qwen2.5-32B-Instruct, Qwen2.5-Coder-7B-Instruct, Qwen2.5-Coder-14B-Instruct,
Qwen2.5-Coder-32B-Instruct; official bf16 Hugging Face weights; `harness/lm_score.py` (transformers, teacher forcing,
b = -log2 p(text + <|im_end|> | Qwen default system prompt, user = context), tokenization as in v3 `lm_prior.py`).
One A100-80GB. Deterministic up to GPU floating-point non-associativity.

## 5. Analysis (frozen: `harness/analyze_g1.py`)
For each of the 6 v3 runs, each pricing model and each condition, using the saved v3 counts (n10, n01, N):
* **G1-primary quantity:** whether the arm-2 configuration (resample/self/3) certifies L > 0 with the exact conditional
  McNemar bound at level 0.05 * 2^-b, with b its price under the `menu` condition. Reported as the number of runs (of 6)
  per pricing model, and the price itself.
* Secondary: the same under `uncond` (does bf16 reproduce the paper's Q4_0 verdict?) and `menu_verbatim`; the
  certification-aware choice among each run's 4 free-text proposals at the new prices (arm 5 analogue); the
  certification-aware choice among the 16 structured configurations when each is charged its own LM price (exploratory).
* Reproduction check: bf16 Qwen2.5-7B-Instruct `uncond` prices vs the paper's Q4_0 prices (expected within about 5%).
* Expectations stated in advance (not endpoints): under `menu`, the price of resample/self/3 falls well below 483 bits but
  stays above its 20-49-bit break-even for every pricing model, so the verdict does not change (0 of 6); under
  `menu_verbatim` it falls to a few bits and certifies in 6 of 6; free-text proposals stay at hundreds of bits under every
  condition and certify in 0 of 6.

## 6. Reporting
All 6 x 3 x 6 verdicts are reported, whatever they are. `results/lm_bits_menu_conditioned.csv` (configuration, model,
condition, bits), `results/g1_verdicts.csv`, `results/g1_summary.json`, the run log, and `results_summary_g1.md`, which
separates the pre-specified quantities above from anything exploratory.
