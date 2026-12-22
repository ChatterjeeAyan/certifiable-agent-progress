# Coding v4: larger open agents, fresh tasks, compute-matched control (GPU)

Pre-registration: `prereg/preregistration_v4.md` (frozen; hashes in `prereg/hashes_v4.txt`). Results summary:
`results/results_summary_v4.md`.

* Pool: 339 LiveCodeBench problems (releases v5+v6, contest date >= 2024-10-01), 234 SEARCH / 105 sealed FRESH.
  `harness/prep4.py LCB_DIR` rebuilds `data/tasks_v4.json` and the hidden tests (written to `$CAP_TESTS`, not included).
* Agents: Qwen2.5-Coder-7B/14B/32B-Instruct (bf16, vLLM), 3 seeds each; the v3 K = 16 knob space unchanged
  (`harness/agent3.py` is byte-identical to v3); proposer Qwen2.5-32B-Instruct; LM prior Qwen2.5-7B-Instruct.
* `harness/runner4.py` (driver; starts/stops a vLLM server per model), `evaluator4.py` (sandboxed LCB grading),
  `agent4.py` (prompts, self tests, compute-matched MBR-exec), `certify4.py` (selection, identical rules to v3),
  `run_analysis4.py`, `make_tables4.py`, `make_figures4.py`.
* Slurm: `slurm/v4.sbatch` (one A100-80GB). Environment variables: `CAP_PY`, `CAP_MODELS`, `CAP_TESTS` (see the script).
* The analysis runs from `data/episodes_v4_<run>.jsonl` (exported without programs as `results/episodes_v4.parquet`) and
  the other files in `data/` without regenerating. `harness/make_figures4_paper.py` is a layout-only variant of the frozen
  figure script (legends moved), written after the runs; its `figures/*_paper.pdf` are the paper's figures.
* **Status (8 Dec 2026): complete.** All 9 runs finished; primary endpoint met (8 of 9 runs certify at 4 bits); S1 not met
  (median bound 0.8 points); compute-matched gain certified in 3 of 9 runs. Scrubbed job logs in `logs/`.

**Anonymized copy.** In `slurm/*.sbatch` the site-specific `#SBATCH --partition/--account/--qos` values are replaced by
placeholders, so these files' sha256 differs from the frozen hash in `prereg/`; nothing else in them was changed.
