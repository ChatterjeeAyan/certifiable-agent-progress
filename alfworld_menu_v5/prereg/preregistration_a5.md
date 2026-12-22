# Pre-registration A5: an environment-level certificate for an agentic menu search (ALFWorld)

Written and frozen **before any A5 agent call on a pool task**. Freeze time and sha256 hashes of code, pools and data
are in `hashes_a5.txt`. Before the freeze the only A5 model calls were a plumbing and timing pilot on 24 ALFWorld
`valid_unseen` games that are not in any pool (4 configurations, Qwen2.5-7B-Instruct; outcomes on those games were seen;
see the Pilot section). The outcome-blind LM pricing of Sec. 4 runs after the freeze, inside the 7B job and before
its first search episode; it depends only on the frozen texts. **No A5 pool outcome has been observed.**

## Pilot (before the freeze; not pool tasks)
H100, Qwen2.5-7B-Instruct, 24 `valid_unseen` games x 4 configurations (c00, c04, c06, c15): success 0.29, 0.42, 0.63,
0.67; no context overflow; maximum 278k prompt tokens per episode (summed over turns); 5,860 episodes per hour. The pilot
fixed nothing except M = 6 games per scene (kept from the design) and the worker count. Pilot file:
`results/pilot/qwen7bX.jsonl`.

## 0. Why this study
Every environment-level certificate in the paper so far failed: SWE-bench (12 repositories), the first ALFWorld study
(108 scenes, 3 games each, LM-priced scaffolds) and the coding studies (contests and families). The theory (Prop. 1,
Thm. 3) says the obstacle at the repository level is the number of environments n, not the method. A5 tests this
prediction on an agentic benchmark with many environments, a pre-registered menu, and sealed environments.

## 1. Backend
* One vLLM OpenAI-compatible server per job (bf16, max model length 32,768, prefix caching, seed 0); 7B and 14B on one
  80-GB GPU (A100, H100 or H200, whichever the cluster schedules first), 32B with tensor parallelism 2. Raw `/v1/completions` with manual Qwen ChatML (`harness/menu5.py`).
* Episodes run in TextWorld-PDDL (`alfworld==0.4.2`, `textworld 1.8.0`, games of the `json_2.1.2_tw-pddl` release, which unpacks to `json_2.1.1/`), at most 40 commands, one
  command per turn, the fixed action parser of the first ALFWorld study (`harness/alfenv.py`, unchanged). An episode
  whose prompt exceeds the context counts as a failure (`overflow` is recorded).
* Driver `harness/run5.py`; resumable; every episode is appended to `results/episodes/{agent}_s{seed}.jsonl`.

## 2. Pool and splits (outcome-blind; `harness/prep5.py`)
* Environments: the 108 ALFWorld train scenes. Seed s in {0,1,2}: scenes ordered by sha256("a5scene|s|scene"); the first
  72 are SEARCH, the last 36 SEALED.
* Games: in each scene, games not used by the first ALFWorld study first, then used ones (19 per seed), each in
  sha256("a5game|s|path") order; the first M = 6 (all, if the scene has fewer: one scene has 4). Pools:
  `data/pool_a5_s{0,1,2}.json` (646 tasks each; SEARCH 432/432/430).
* Outcome: `won` from TextWorld within 40 commands (binary).

## 3. Agents and decoding
Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Qwen2.5-32B-Instruct (official bf16). Greedy decoding (temperature 0),
max 160 new tokens per turn, stop at `<|im_end|>`. Per-request seed = first 32 bits of sha256(tag) + step. Seeds 0-2 differ in
the scene split and the game draw. Run order: 7B s0-s2 and 14B s0-s2 (in parallel, one GPU each), and 32B s0-s2 when two GPUs are free. The GPU type does
not change the decoding rule; bf16 kernels can differ slightly across GPU types, so each run records `nvidia-smi` in its log.

## 4. Hypothesis space and priors
* **Menu** (`harness/menu5.py`): 16 configurations = 4 binary knobs: EXAMPLES 0|2 (solved demonstrations of the same task
  type from `valid_unseen` scenes, `data/demo_bank.json`, unchanged from the first study), REASONING off|on (a "Think:"
  line), VALID COMMANDS off|on (the list of currently admissible commands appended to every observation), STRATEGY
  generic ("Complete the task.") | expert (the fixed expert-style paragraph of the first study). Default c00 = all off.
  Uniform prior: **b = 4 bits**.
* **Text price** (`harness/price5.py`, outcome-blind): b_text(h) = -log2 P(serialize(h) + <|im_end|> | META_PROMPT_A5)
  under Qwen2.5-7B-Instruct bf16, computed by the 7B job before its first episode (`data/lm_bits_a5.jsonl`). The
  prices are not known at the freeze; the S2 prediction below is stated for whatever they turn out to be.

## 5. Certificates and selection rule (`harness/certs5.py`)
* Environment level (primary): per-scene mean differences D_j = Z_j(h) - Z_j(c00) over the SEARCH scenes; predictable
  plug-in betting lower bound on E[(D+1)/2] (certbounds.betting_lower, 200 fixed orderings, seed 0) at level
  delta 2^-b, delta = 0.05; L_env = 2 lb - 1. Also reported: kl and empirical-Bernstein bounds, product-bet evidence bits.
* Task level (secondary): exact conditional McNemar size bound and sign-test evidence bits.
* **Selection rule:** among the 15 non-default configurations, the one with the largest L_env at 4 bits (ties: smaller
  index). The selection is appended to `results/selections_a5.jsonl` with a UTC timestamp and the sha256 of the episode
  file **before any SEALED task is run**; `run5.py sealed` refuses to run otherwise.

## 6. Endpoints
* **P1 (primary).** L_env(selected) > 0 at b = 4 bits in **at least 7 of 9 runs**.
* **S1.** Task-level McNemar bound > 0 at 4 bits for the selected configuration (count of runs).
* **S2 (text price; prediction registered now).** For each run, the certificates of the selected configuration at its
  text price b_text. Prediction: for every configuration with b_text > n - log2(1/delta) = 72 - 4.32 = 67.68 bits, the kl
  and empirical-Bernstein environment-level certificates do not certify (Prop. 1; this is a theorem, so a violation would
  indicate a bug, so this part is a check of the code, not an empirical endpoint); we also predict that the betting
  certificate, which is not top-monotone and so is not covered by Prop. 1, does not certify at the text price in any run.
* **S3 (sealed scenes).** The selected configuration and c00 on the 36 SEALED scenes: observed Delta_env and Delta_task,
  and their 0-bit certificates. Coverage check: in how many runs the sealed observed Delta_env is at least the SEARCH
  L_env (expected: all runs, up to sampling error of the sealed estimate).
* **S4 (compute).** Mean prompt and completion tokens per episode, selected vs c00.
* **S6 (does n matter, within this study).** For n in {12, 24, 36, 48} and 50 random subsets of the 72 SEARCH scenes
  per run (subset seeds from sha256("a5sub|agent|seed|n|draw")), re-apply the selection rule on the subset (env-level
  betting bound with 50 orderings) and record whether the selected configuration certifies at 4 bits; report the
  certified fraction by n and agent, with n = 72 as the full sample. Prediction: the fraction rises with n, and is
  lower at n = 12 than at n = 72 in every agent. This is the within-study analogue of SWE-bench's 12 repositories.
* **S7 (small gaps).** The selected configuration against the runner-up under the same rule (second-largest L_env at
  4 bits), with both chosen from the menu: b = 8 bits. Report L_env (betting) and the task-level McNemar bound. This
  is the A5 analogue of a record jump, whose gain is small. No directional prediction.
* **S5 (exploratory).** Empirical-best selection; a 36/36 scene-level holdout inside SEARCH certified at 0 bits;
  per-knob main effects.

## 6a. Known limitations of the design (stated before the freeze)
* The menu's demonstrations and expert strategy text come from the first ALFWorld study, which ran a 7B agent on the
  same 108 training scenes; the menu was written without reference to A5 outcomes, but the scenes are not new to us.
  The SEALED scenes are sealed with respect to A5 only.
* The default (c00) is weak by design (no demonstrations, no admissible-command list); the knobs are known to help.
  P1 therefore tests whether 72 environments suffice for a large gain at a 4-bit price; S6 and S7 test how this depends
  on n and on the size of the gain.
* The 9 runs share the 108 scenes (seeds change the split and the game draw), so they are not independent replications.
* The environment-level estimand is a fresh scene from the law that generated the 108 training scenes, not the
  `valid_unseen` scenes.

## 7. Reporting
All runs are reported, whatever the outcome. Deviations from this document are dated and listed in
`prereg/deviations_a5.md`. Episode files are released with the trajectories (actions only).
