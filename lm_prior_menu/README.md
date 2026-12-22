# G1: menu-conditioned LM prior (re-pricing the v3 search)

Pre-registration: `prereg/preregistration_g1.md` (hashes `prereg/hashes_g1.txt`). Results: `results/results_summary_g1.md`,
`results/lm_bits_menu_conditioned.csv` (configuration, model, condition, bits), `results/g1_verdicts.csv`.

`harness/make_items_g1.py` builds the 40 v3 texts x 3 contexts; `harness/lm_score.py` prices them (bf16, teacher forcing;
also used by v4); `harness/analyze_g1.py` re-certifies the saved v3 outcomes at the new prices. Slurm: `slurm/g1.sbatch`.

**Status (7 Dec 2026): complete.** Under the primary `menu` condition resample/self/3 costs 156-223 bits and certifies
in 0 of 6 v3 runs for all 6 pricing models; listed verbatim it costs 0.3-10.4 bits and certifies in 6 of 6. Scrubbed job
logs in `logs/`.

**Anonymized copy.** In `slurm/*.sbatch` the site-specific `#SBATCH --partition/--account/--qos` values are replaced by
placeholders, so these files' sha256 differs from the frozen hash in `prereg/`; nothing else in them was changed.
