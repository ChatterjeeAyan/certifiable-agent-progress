# G1 results: menu-conditioned LM prior (re-pricing of the v3 search)

Pre-registration: `prereg/preregistration_g1.md`, frozen 2026-12-07 05:46:04 UTC (`prereg/hashes_g1.txt`; all 11 hashes
re-verified after the run). Scoring job: one A100-80GB, 6 models x 120 items, 2026-12-07 07:15-07:25 UTC (`logs/g1_job485582.log`).
Analysis: `harness/analyze_g1.py` (frozen), outputs `results/lm_bits_menu_conditioned.csv`, `results/g1_verdicts.csv`,
`results/g1_summary.json`. This study changes only the *price* of the six v3 runs; their outcomes are those published.

## Pre-specified quantities

### G1-primary: does resample/self/3 certify (exact McNemar, delta 2^-b) at its `menu` price?

| Pricing model (bf16) | `uncond` bits | **`menu` bits** | `menu_verbatim` bits | certified runs: uncond / **menu** / verbatim | arm-2 L under `menu` (points) |
|---|---:|---:|---:|:-:|---:|
| Qwen2.5-7B-Instruct | 506.6 | **223.0** | 6.5 | 0 / **0** / 6 | -53.7 to -52.6 |
| Qwen2.5-14B-Instruct | 468.4 | **201.7** | 7.2 | 0 / **0** / 6 | -50.3 to -48.7 |
| Qwen2.5-32B-Instruct | 476.3 | **196.7** | 0.3 | 0 / **0** / 6 | -49.6 to -47.7 |
| Qwen2.5-Coder-7B-Instruct | 368.3 | **155.7** | 10.4 | 0 / **0** / 6 | -42.6 to -38.0 |
| Qwen2.5-Coder-14B-Instruct | 368.2 | **180.7** | 9.0 | 0 / **0** / 6 | -47.0 to -44.2 |
| Qwen2.5-Coder-32B-Instruct | 451.7 | **222.4** | 2.0 | 0 / **0** / 6 | -53.6 to -52.6 |

* **Under the primary `menu` condition the verdict does not change: 0 of 6 runs certify for every one of the 6 pricing
  models.** Describing the knob menu to the prior lowers the price of resample/self/3 by a factor of 2.0-2.4 (from
  368-507 to 156-223 bits), but it remains 3-11 times the configuration's largest certifiable budget in each run
  (20.4-48.7 bits; per run 46.1, 41.0, 48.7 for 1.5B seeds 0-2 and 36.1, 23.1, 20.4 for 3B seeds 0-2).
* Under `menu_verbatim` (the 13 rendered texts listed as options) the price falls to 0.3-10.4 bits and the configuration
  certifies in **6 of 6 runs for every pricing model** (L from +1.2 to +10.4 points).
* Free-text proposals: under every model and condition the certification-aware choice among each run's 4 proposals costs
  372-628 bits and certifies in **0 of 6** runs (all 24 proposals: 366-942 bits).

All three expectations stated in advance (Sec. 5 of the pre-registration) held for all 6 pricing models.

### Reproduction check (bf16 Qwen2.5-7B-Instruct `uncond` vs the paper's Q4_0 prices, 40 texts)
Median relative difference 2.5% (pre-registered expectation: within about 5%). Eight of the 40 texts differ by more than
5%; the largest relative difference is the shortest text, the default instruction (44.0 bits in bf16 vs 39.9 in Q4_0,
+10.3%); the largest absolute difference is 36.8 bits on a free-text proposal. The arm-2 configuration costs 506.6 bits in
bf16 vs 483 in Q4_0 (+4.9%). No verdict depends on the quantization: at both prices it certifies in 0 of 6 runs.

### Secondary: LM-prior structured search (each of the 16 configurations charged its own LM price)
Under `uncond` and `menu`, for all 6 pricing models, the certification-aware choice is the default (a configuration
cannot certify a gain over itself), so this arm certifies 0 of 6. Under `menu_verbatim` it chooses resample/self/3 (32 of
36 model x run cells) or resample/self/2 (4 of 36) and certifies 6 of 6 for every model.

## Exploratory (not pre-specified)
* **Where the menu-conditioned bits go** (Qwen2.5-7B-Instruct, `menu`): the 0-attempt default text costs 36.6 bits; the
  6 texts with problem-statement tests cost 125-138 bits; the 6 with self-written tests cost 223-233 bits. The price
  tracks the *length of the wording* that renders each choice, not the number of choices: the description of
  self-written tests alone adds about 90 bits, although it encodes one binary knob. Under `menu_verbatim` the same 16
  texts cost 6.5-30.7 bits, with the 3-attempt configurations cheapest (6.5-8.2 bits) and the default the most expensive
  (30.7 bits), so the verbatim prior is not uniform either (a uniform choice among 13 texts would cost 3.7 bits).
* **Model family:** under `uncond`, Coder-7B and Coder-14B price arm 2 lower (368 bits) than the general-purpose models
  (468-507 bits) and Coder-32B (452 bits); under `menu` all six lie within 156-223 bits.
* **Reading.** A prior must know the hypothesis space as a list of *labels*, not as a description of it, to charge
  roughly log2 K bits. An LM told *what* the knobs are still pays for every token of the paraphrase that turns a choice
  into text. This supports the paper's recommendation to price structured choices with a structured prior and to reserve
  LM-likelihood priors for genuinely free-text changes.

## Run log and incidents (reported in full)
1. **Job 485469 failed** before scoring anything new: `transformers` needs the `accelerate` package for
   `device_map="cuda"`, which was not installed in the environment. `accelerate` was installed (no frozen file changed)
   and the job resubmitted as 485582, which completed. Both logs are in `logs/` (machine paths replaced by placeholders
   with `common/scrub_log.py`).
2. **Stand-in output file removed before the real run.** A local smoke test of the pipeline before the freeze wrote a file
   `results/lm_bits_g1_raw.jsonl` with placeholder prices for Qwen2.5-7B-Instruct; it was synchronized to the cluster
   with the code. Because `lm_score.py` skips (id, condition, model) triples already present, the failed job 485469
   skipped the Qwen2.5-7B step ("nothing to do" in its log). The file was deleted on both machines before job 485582,
   which scored all 6 x 120 items afresh (720 rows; 40 texts x 3 conditions per model, no duplicates). No placeholder
   value enters any reported number. The deletion did not touch any frozen file.
3. GPU time: about 10 minutes (model loading dominates; scoring took 16 s to 139 s per model).
