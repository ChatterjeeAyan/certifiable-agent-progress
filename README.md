# How much of agent-benchmark progress is certifiable?

Code, data and results for the paper *How Much of Agent-Benchmark Progress Is Certifiable?* by Ayan Chatterjee (BioClarity AI, Inc.; School of Electrical and Computer Sciences, IIT Bhubaneswar). The paper asks which reported gains on agent benchmarks such as SWE-bench survive a lower confidence bound that stays valid under adaptive selection. Each choice made after seeing results is charged by its description length, in bits.

## Quick start: certify your own comparison

`certify/` is a small tool (numpy and scipy only) for the bit accounting the paper recommends. Give it per-task
pass/fail outcomes of two systems, optionally with a repository column, and the number of bits your search spent:

```bash
python certify/certify.py compare outcomes.csv --env repo --bits 4   # evidence in bits, certificates at b = 4
python certify/certify.py plan                                       # wins needed per bit budget; repository limits
```

A claim is certified when its evidence exceeds the bits spent plus log2(1/delta). With no losses, each bit of
selection costs one more clean win. See `certify/README.md`.

## Layout

| Directory | Contents | Compute |
|---|---|---|
| `swebench_audit/` | Retrospective certification of public SWE-bench submissions (Verified, Lite, Multilingual): data build, certificates, record-chain analysis, holdout splits, robustness and leave-one-repository-out audits, an independent re-implementation of the betting bounds, an exploratory recount with the exact sign test (`robustness/sign_test_counts.py`), the recount with the heterogeneity-valid mixture test (`robustness/mixture_sign_counts.py`), the bounded-downside sensitivity analysis (`robustness/bounded_downside.py`) the certified cumulative progress over all pairs of records with Figure 1 (`robustness/cumulative_progress.py`, `robustness/fig_certified_progress.py`), the error rate of the t-test on centred repository differences (`robustness/t_test_size.py`) and the evidence-in-bits figure of the appendix (`robustness/fig_evidence_bits.py`) | CPU |
| `theory/` | Certificate library and Monte Carlo checks for every theorem (v1, v2, v3 simulations), plus the theory notes with full statements | CPU |
| `theory/heterotask/` | Numerical checks for the paired tests under heterogeneous tasks (size of the discordant-pair bound, exhaustive search for the exact sign test) | CPU, minutes to hours |
| `alfworld_menu_v5/` | Study A5: pre-registered ALFWorld menu study with scenes as environments (16 configurations, Qwen2.5 7B/14B/32B, 3 seeds, 72 search and 36 sealed scenes per seed), its preregistration and frozen hashes | 1 H100 (7B, 14B) or 2 H200 (32B), vLLM; about 17 GPU-hours |
| `alfworld_case_study/` | LLM-proposed scaffold search on ALFWorld with Qwen2.5-7B (llama.cpp), the LLM-likelihood prior, certification | CPU run; GPU optional |
| `coding_v2_pilot/` | Pre-registered HumanEval+/MBPP+ pilot (primary endpoint not met), its preregistration, amendment, data and results | CPU run |
| `coding_v3_replication/` | Pre-registered replication (primary endpoint met 6/6), with the frozen pre-registration snapshot in `frozen/` | CPU run |
| `lm_prior_menu/` | Study G1: the v3 search re-priced by six bf16 Qwen2.5 models with and without the knob menu in the prior's context (pre-registered, frozen hashes) | 1 GPU, ~10 min |
| `coding_v4_fresh/` | Study G2 (coding v4): Qwen2.5-Coder 7B/14B/32B agents, 3 seeds, 339 LiveCodeBench problems released after the 7B agent (61 predate the 14B/32B weights; see the dated correction), the v3 knob space unchanged, and a compute-matched control (pre-registered, frozen hashes) | 1 A100-80GB, vLLM |
| `repobench_menu_v6/` | Study R6: RepoBench with GitHub repositories as environments (930 repositories in 3 blocks, 16 prompt scaffolds, 3 open code models). Protocol, harness and analysis; see its `README.md` for the status | 1 GPU with 80 GB |
| `certify/` | Command-line tool and library for bit accounting: task- and repository-level evidence in bits, McNemar and product certificates, planning tables; tests against the stored results | CPU, seconds |
| `common/host_shim.py` | Stand-in for the platform `host` object (OpenAI-compatible endpoint), so the coding harness runs elsewhere | |
| `common/scrub_log.py` | Replaces machine paths and host names in cluster job logs before they enter the repository | |
| `figures/` | Figure PDFs used in the paper | |
| `docs/` | The literature survey notes and the AI disclosure statement | |

## Reproducing

- **SWE-bench audit.** The per-instance results come from the public `SWE-bench/experiments` repository. The analysed snapshot is `swebench_audit/data/swebench_tidy.parquet`. The scripts in `swebench_audit/src` rebuild every table and figure from it (`swebench_certify.py`, `swebench_progress.py`, `swebench_figures.py`). The robustness scripts are in `swebench_audit/robustness`.
- **Theory.** `python theory/src/<sim>.py`. Results land in `theory/sim_out`. Some scripts expect to be run from `theory/`, with `src/` on the path.
- **ALFWorld.** See `alfworld_case_study/SETUP_NOTES.md`. Requirements:
  - `alfworld==0.4.2` and `textworld`;
  - the game data from `alfworld-download`;
  - Qwen2.5-7B-Instruct Q4_0 GGUF, from Hugging Face.
- **G1 (menu-conditioned prior).** `sbatch lm_prior_menu/slurm/g1.sbatch` with `CAP_PY` (Python with `torch`, `transformers`, `accelerate`) and `CAP_MODELS` (directory of Hugging Face model folders) set; `harness/analyze_g1.py` rebuilds every G1 number from `results/lm_bits_g1_raw.jsonl`.
- **G2 (coding v4).** From `coding_v4_fresh/`: `python harness/prep4.py <dir with LiveCodeBench test5.jsonl, test6.jsonl>` rebuilds the pool and the hidden tests (outside the repository, `$CAP_TESTS`); `sbatch slurm/v4.sbatch run` runs the 9 pre-registered runs (resumable); `harness/run_analysis4.py`, `make_tables4.py` and `make_figures4.py` rebuild the results from the per-run episode files `data/episodes_v4_<run>.jsonl` (also exported, without program texts, as `results/episodes_v4.parquet`).
- **Sign-test recount (exploratory).** From `swebench_audit/data`: `python ../robustness/sign_test_counts.py` (outputs in `results/robustness/sign_test_*`).
- **Cumulative progress, Figure 1, t-test size (exploratory).** From `swebench_audit/`: `python robustness/cumulative_progress.py`, then `python robustness/fig_certified_progress.py`; `python robustness/cumulative_bounded.py` (loss limits), `python robustness/repos_needed.py` (repositories needed), `python robustness/family_and_charge.py` (larger charges, bootstrap family, Multilingual pairs), `python robustness/t_test_size.py` and `python robustness/t_test_size_tail.py` (outputs in `results/robustness/` and `figures/`); `python robustness/single_attempt_cumulative.py` (cumulative rise on single-attempt submissions and the clean-win evidence).
- **Heterogeneity-valid recount, bounded downside, evidence in bits.** From `swebench_audit/data`: `python ../robustness/mixture_sign_counts.py`, `python ../robustness/bounded_downside.py` (add `--pool-small` for the pooled variant), `python ../robustness/random_effects.py`, `python ../robustness/records_per_date.py` (run from `swebench_audit/`; one record per submission date), `python ../robustness/fig_evidence_bits.py` (outputs in `results/robustness/` and `figures/`).
- **A5 (ALFWorld menu study).** From `alfworld_menu_v5/`: `python harness/prep5.py` builds the scene splits (needs `ALFWORLD_DATA`); `sbatch slurm/a5.sbatch <agent> <model dir> <TP> pilot|price|main` runs the pilot, the text pricing and the 3 pre-registered seeds (search, frozen selection, sealed scenes); `python harness/analysis5.py` rebuilds every registered A5 number from `results/episodes/`, `python harness/explore_fixedN5.py` and `python harness/explore_scenes_needed5.py` run the two exploratory analyses (not pre-registered: subsampling at a fixed number of tasks, and resampling to more scenes), `python harness/price_of_validity.py` compares every environment-level test on the registered selections (exploratory), then `python harness/tables5.py` writes the appendix tables and `python harness/make_figures5.py` draws Figure 2. The preregistration, its hashes and the log of operational deviations are in `prereg/`.
- **R6 (RepoBench menu study).** From `repobench_menu_v6/`: `./run_local.sh data` rebuilds the task pool at a pinned dataset revision and checks its hash; the other steps are listed by `./run_local.sh`. GPU packages: `requirements-gpu.txt`.
- **certify tool.** `python certify/test_certify.py` checks it against the stored results.
- **G3 (SWE-bench Multilingual product certificate).** Not run; `swebench_audit/robustness/g3_power.py` is the design calculation that decided this (`results/robustness/results_summary_g3.md`).
- **Coding studies.** See each `prereg/` directory, `harness/runner.py` / `runner3.py` (resumable, cached), and `harness/run_analysis*.py`. The analyses run from the saved episode tables (`results/episodes_*.parquet`) without regenerating.

### Small edits relative to the run-time code

These edits make the code portable. The frozen snapshots are unchanged.
- `PY_EVAL` and `LOCAL_PY` in `runner.py` read environment variables instead of machine-specific absolute paths.
- `n_gpu_layers` in the llama.cpp engines reads `N_GPU_LAYERS` (default 0, which means CPU, as run).
- Absolute ALFWorld game paths in `alfworld_case_study/data/*.json` were made relative to the working directory: `alfworld_data/...`.

## Not included

These items are large, re-downloadable or third-party:
- model weights (Qwen2.5 GGUF files and the bf16 Hugging Face weights used by G1 and G2);
- LiveCodeBench source files and hidden tests (G2; re-downloadable, hashed in `coding_v4_fresh/prereg/hashes_v4.txt`);
- the ALFWorld ground-truth pickle;
- a platform-specific CPU build of llama-cpp-python;
- the R6 task pool (third-party source code; rebuilt by `repobench_menu_v6/run_local.sh data` and checked by hash);
- generation and evaluation caches;
- full texts of other papers used in the literature checks.

## Environment

Python 3.11. Core packages: `numpy pandas scipy matplotlib pyarrow`. Experiments also need `llama-cpp-python==0.3.38`, `alfworld==0.4.2` and `textworld`; G1 and G2 need `torch`, `transformers`, `accelerate` and `vllm` (G2 was run with vLLM's OpenAI-compatible server on one A100-80GB). The coding studies use EvalPlus data (HumanEval+ and MBPP+), which is included under `coding_v2_pilot/data` and is distributed under its own Apache-2.0 licence.

## AI use

The analysis, experiments and drafts were produced with substantial assistance from an AI research system. See `docs/ai_disclosure.md`.

## Licence

The code is released under the MIT licence (see `LICENSE`). Third-party data keep their own licences: EvalPlus data (Apache-2.0) and the SWE-bench results derived from the public `SWE-bench/experiments` repository.
