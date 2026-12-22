# Pre-registration R6: repository-level certificates on a benchmark with hundreds of repositories (RepoBench)

Written and frozen **before any model call on a task of the three main blocks**. Freeze time and sha256 hashes of the code
and the pool are in `hashes_r6.txt`. Before the freeze the only model calls were a pilot on 147 tasks from 60 other
repositories (outcomes seen; Sec. 7).

## 0. Question
SWE-bench Verified has 12 repositories, and no certificate of the paper supports a repository-level claim about a record.
Does a repository-level claim about a selected coding scaffold certify when the benchmark has hundreds of repositories, and
how does this depend on their number? Reviews of the previous draft asked for environments that we had not used before, a
sensible default, more than one model family, and runs that do not share environments.

## 1. Tasks and environments (`harness/prep6.py`, outcome-blind)
RepoBench v1.1 Python (`tianyang/repobench_python_v1.1`, revision 8a7cf0c8; repositories created or updated October to
December 2023; deduplicated by its authors against The Stack v2), splits `cross_file_first` and `cross_file_random`: predict
the next line of a file given the file so far, its imports and the definitions its imports point to. Environment = GitHub
repository, one per owner. After the filters in the script, 950 repositories have at least 4 tasks; the first 930 in hash order
form 3 disjoint blocks of 310 (240 SEARCH + 70 SEALED), 4 tasks each. Outcome: exact match of the first generated non-empty,
non-comment line with the target line after stripping white space (binary).

## 2. Agents
`bigcode/starcoder2-7b`, `deepseek-ai/deepseek-coder-6.7b-base`, `Qwen/Qwen3-Coder-30B-A3B-Instruct`, official weights (revisions pinned in `harness/run6.py`), bf16,
vLLM offline, greedy decoding, at most 96 new tokens, raw completion prompts. 3 agents x 3 blocks = 9 runs. Runs of one agent
use disjoint repositories; runs of different agents on one block share them. The training data of the first two predate the
benchmark's repositories (the third's may not).

## 3. Menu (`harness/menu6.py`)
16 scaffolds = 4 binary knobs: cross-file budget 512 | 2048 tokens; in-file budget 1536 | 6144 tokens; snippet ranking by BM25 |
definitions not yet used in the file first, then BM25; a second retrieval pass whose query includes a drafted line (after
RepoCoder) off | on. Default c00 = all off, a BM25 retrieval prompt of 2048 tokens modelled on CrossCodeEval's. Uniform prior,
b = 4 bits. The menu was written before the pilot and was not changed after it.

## 4. Certificates and selection (`harness/certs6.py`)
D_j = mean success of a configuration minus that of c00 over the 4 tasks of repository j. Primary certificate: the
predictable plug-in betting bound on E[(D+1)/2] (200 fixed orderings, truncation 0.75; same code as study A5) at level
0.05 * 2^-4. Selection: the configuration of the 15 with the largest bound on the SEARCH repositories (ties: smaller index), logged
with time and file hash before any SEALED task of that block runs.

## 5. Endpoints
All are computed by `harness/analysis6.py`, written before the freeze and tested only on synthetic outcomes; the P1 threshold is read from
`prereg/p1.json`.
* **P1 (primary).** The betting bound of the selected configuration is positive at 4 bits in at least @@P1@@ of 9 runs.
* **S1 (other certificates, same selections).** kl, empirical Bernstein, product bet (evidence >= 8.32 bits), one-sided cluster
  t-test; counts of 9, all reported side by side.
* **S2 (number of repositories).** For n in {12, 41, 72, 120, 240}, 200 random subsets of the SEARCH repositories per run
  (one subset, the full set, at n = 240; 50 orderings for the betting bound): fraction in which the selection rule certifies at 4 bits; same for the t-test and the product
  bet with their own selections. n = 12 and 41 are the repository counts of SWE-bench Verified and Multilingual.
  Prediction: 0 at n = 12 for the betting bound and the product bet in every agent.
* **S3 (sealed).** Gain of the selected configuration on the 70 SEALED repositories, its 0-bit betting bound, and in how many runs the
  sealed gain is at least the SEARCH bound.
* **S4 (task level).** McNemar bound at 4 bits; the discordant-pair bound, valid for heterogeneous tasks.
* **S5 (small gaps).** Selected against runner-up at 8 bits (betting bound).
* **S6 (cost).** Mean prompt tokens, selected and default.

## 6. Known limitations (stated before the freeze)
Next-line completion is not an agentic task: a scaffold builds a prompt, calls the model once or twice and is scored by exact match,
which rejects correct variants. Larger budgets are knobs, so part of a gain is bought with tokens (S6). The estimand is a new
repository from the population RepoBench sampled (with at least 4 tasks), not any repository. Nothing is compute-matched.

## 7. Pilot (before the freeze)
@@PILOT@@

## 8. Reporting
All runs are reported whatever the outcome; deviations go to `prereg/deviations_r6.md` with dates.
