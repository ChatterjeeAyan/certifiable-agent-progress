# SWE-bench retrospective certification: refresh of 2 December 2026

Supersedes `results_summary.md` (snapshot of 30 Nov 2026) for the items below. Everything not listed in §3–§5 is unchanged and remains as stated in that file.

## 1. Re-pull

* `git clone` of `github.com/SWE-bench/experiments` on 2 Dec 2026 (12:48 UTC), sparse checkout of `evaluation/{verified,lite,multilingual}`.
* **HEAD of `main` = `40f164d5b8f1d249bf95a6df8b74b577fd8e519d`** (commit date 2026-09-03 01:24:30 UTC). This is the same commit as the 30 Nov 2026 snapshot. `git ls-remote` confirms `HEAD` and `refs/heads/main` point to it.
* **No new submissions have been merged since the previous snapshot.** Directory counts: Verified 182, Lite 84, Multilingual 14, the same as before. The set of (split, directory) pairs is identical.
* Latest public submission per split (directory-name date): Verified `20260901_mini-v2.4.2_gemini-3-5-flash` (1 Sep 2026); Multilingual `20260902_mini-v2.4.6_gemini-3-5-flash` (2 Sep 2026); Lite `20250911_isea_claude-3.5-sonnet-20241022` (11 Sep 2025).
* Not included: 62 pull requests are open on the repository, and 25 of them were opened after the last commit. Unmerged pull requests are unreviewed and do not appear in the public results, so the inclusion rule (merged directories on `main` only) is unchanged. PR titles include claims that are implausible on their face: #519 reports 500/500 on Verified, and #513 reports 91.2%. PR titles are listed in `open_prs_snapshot_20261202.csv`, fetched from the GitHub API on 2 Dec 2026.
* Exclusion rules are unchanged, and so are the resulting counts. Verified: 173 parsed, 9 excluded (7 `no_per_instance_data`, 2 `inconsistent_with_metadata`). Lite: 84/84 parsed. Multilingual: 14/14 parsed (41 repositories in the parsed data).
* Re-running `build_swebench_data.py`, `swebench_certify.py` and `swebench_progress.py` on the fresh checkout reproduces every earlier output exactly: the per-instance outcomes in `swebench_tidy.parquet` (115,900 rows), the status column of `swebench_submissions.csv`, and all nine result CSVs (`cert_submissions`, `cert_sota_jumps`, `cert_chain`, `cert_lookback`, `cert_pairs_same_model`, `cert_pairs_mini_adjacent`, `cert_fraction_by_bits`, `repo_heterogeneity`, `cert_holdout`). The maximum absolute numeric difference is 0, and the non-numeric columns are equal. The four LaTeX tables generated from these files are byte-identical to the previous ones.

## 2. Analysis window (recomputed from `swebench_submissions.csv`, `cert_sota_jumps.csv`)

* Verified submission dates run from 10 Oct 2023 to 1 Sep 2026. Of the directories, 14 are dated 2026: 13 in February and 1 in September. Twelve of these 14 are parsed; the other two are `20260219_mini-v2.0.0_gpt-5-2-codex` (no per-instance file) and `20260226_mini-v2.0.0_gemini-3-pro-high` (file inconsistent with its metadata).
* Verified "all" board: 32 point-estimate SOTA jumps, all since 2024, running from 2 Apr 2024 (first) to 5 Dec 2025 (last), with the best score going from 4.4% to 79.2% and a median jump of 1.7 points. The record of 79.2% (396/500) was set on 5 Dec 2025 by `sonar-foundation-agent_claude-opus-4-5` and tied on 15 Dec 2025 by `livesweagent_claude-opus-4-5`. **No 2026 submission beats it.** The best 2026 Verified submission is `20260217_mini-v2.0.0_claude-4-5-opus-high` at 76.8% (384/500); the largest reported 2026 rate, counting the excluded directories, is also 76.8%.
* Lite: 17 jumps from 2 Apr 2024 to 25 Jun 2025. Multilingual: all 14 submissions are from 2026, and its 3 jumps all fall on 13 Feb 2026.

## 3. mini-SWE-agent board (Verified, fixed scaffold): the 2026 step

There are 6 point-estimate records between 26 Jul 2025 and 17 Feb 2026 (`tab_swebench_mini_board.tex`, `fig_swebench_mini_board`):

| date | new record | Δ (pts) | n10/n01 | paired CP lb, b=0 | b=8 |
|---|---|---|---|---|---|
| 2025-07-26 | mini-v1.0.0 claude-sonnet-4 (64.8%) | +43.8 | 228/9 | +37.8 | +32.2 |
| 2025-08-02 | mini-v1.0.0 claude-4-opus (67.6%) | +2.8 | 42/28 | −1.9 | −5.9 |
| 2025-09-29 | mini-v1.13.3 sonnet-4-5 (70.6%) | +3.0 | 45/30 | −1.8 | −6.0 |
| 2025-11-18 | mini-v1.15.0 gemini-3-pro-preview (74.2%) | +3.6 | 44/26 | −1.1 | −5.1 |
| 2025-11-24 | mini-v1.16.0 claude-opus-4-5 (74.4%) | +0.2 | 29/28 | −4.1 | −7.8 |
| 2026-02-17 | mini-v2.0.0 claude-4-5-opus-high (76.8%) | +2.4 | 31/19 | −1.6 | −5.1 |

* Only 1 of the 6 records (17%) is certifiable against the immediately preceding record, and that holds at every b from 0 to 64 (exact paired CP and betting). No record is certifiable at the repository level.
* **Greedy certified chain** (exact paired CP; certified steps at b = 0/8/16/32/64: 3/2/2/1/1; betting 3/2/2/1/1; repository-level betting 1/0/0/0/0):
  * b=0: Llama-4-Maverick 21.0% → claude-sonnet-4 64.8% (lb +37.8) → sonnet-4-5 70.6% (29 Sep 2025, lb +0.9) → **claude-4-5-opus-high 76.8% (17 Feb 2026, lb +1.8 points = 0.0184)**.
  * b=8: … → gemini-3-pro-preview 74.2% (18 Nov 2025, lb +0.05). No 2026 step.
  * b=16: … → claude-sonnet-4 64.8% → **claude-4-5-opus-high 76.8% (17 Feb 2026, lb +0.3)**.
  * Repository level, b=0: Llama-4-Maverick → claude-4-opus 67.6% (2 Aug 2025, lb +0.040). Nothing at b ≥ 8.
* So the 2026 step (70.6% → 76.8%, lb 0.018 at b=0) is a **certified-chain step against the certified leader of September 2025, not the 2026 point-estimate record**. The record itself (+2.4 points over 74.4%) is not certifiable (lb −1.6 points). For the 2026 record to become certifiable, the baseline has to go back 3 records at b=0 (sonnet-4-5 at 70.6%, lb +1.84), 4 at b=8 (claude-4-opus at 67.6%, lb +0.60) and 5 at b=16 (claude-sonnet-4 at 64.8%, lb +0.33).
* Across all boards, the only certified-chain steps dated 2026 are the two mini-SWE-agent steps above (b=0 and b=16) and one Multilingual step on 13 Feb 2026 (claude-4-5-haiku → claude-4-6-opus, lb 0.0007 at b=0). The Multilingual betting chain also has one step at b=0.

## 4. Full sample versus holdout over 500 random splits (new, fixed seed)

Script `swebench_holdout_splits.py`; outputs `holdout_random_splits.csv` (one row per split × partition) and `holdout_random_summary.csv`. Each partition is a uniformly random 50/50 split of the task set (250/500 on Verified), shared by all submissions. Generator: `numpy.random.default_rng(20270122).spawn(3)`, one child per split in the order verified, lite, multilingual. Holdout certificate L_H = CP at b=0 on the held-out half. Full-sample certificate L_F(b) = CP on all tasks at δ2^{-b}. "Larger" is strict.

| Verified (173 submissions) | mean over 500 splits | MC s.e. | 2.5–97.5% over splits | SHA-256 split |
|---|---|---|---|---|
| median L_H | 51.3% | 0.08 | 47.8–55.0 | 52.9% (254 tasks) |
| median L_F, b=0 / 8 / 16 | 52.8% / 48.6% / 45.8% | — | — | same |
| submissions with an easier held-out half | 46.6% | 1.3 | 2.9–95.1 | 85.5% (median +1.43 pts) |
| **full sample larger, b=0** | **77.6%** | 1.0 | 18.5–99.4 | 50.9% |
| **full sample larger, b=8** | **12.7%** | 0.7 | 0.0–61.3 | 1.7% |
| **full sample larger, b=16** | **1.0%** | 0.13 | 0.0–6.1 | 1.2% |
| same with PAC-Bayes-kl on both sides, b=0 / 8 / 16 | 92.1% / 56.7% / 19.4% | 0.6 / 1.2 / 0.9 | — | 82.7% / 16.8% / 2.9% |

* The previous text's approximations ("about 78%, 13–14% and 1%", median L_H 51.2%) came from an unrecorded seed. With the documented seed the exact values are **77.6%, 12.7% and 1.0%**, with median L_H **51.3%**. As a check, four other seeds (1, 2, 3, 2027) give 76.6–78.5%, 12.1–13.6%, 0.9–1.1% and 51.2–51.3%, which is consistent with the Monte Carlo standard errors.
* Variation between splits is large: on a single split, the b=0 fraction ranges from 18.5% to 99.4% (central 95%). It tracks the share of submissions whose held-out half is easier (`fig_swebench_holdout_splits`, left).
* Lite (84 submissions): 76.2% / 13.6% / 1.8% (SHA split 95.2% / 11.9% / 1.2%). Multilingual (14 submissions): 77.2% / 11.0% / 0.4%.

## 5. Files (this refresh)

* Data (checkpoint): `swebench_tidy.parquet`, `swebench_submissions.csv`, `cert_chain.csv` (new versions, content unchanged), `holdout_random_splits.csv`, `holdout_random_summary.csv` (new).
* Code: `swebench_holdout_splits.py` (new); `swebench_figures.py` (new version that adds `fig_leaderboard_v2`, `fig_mini_board`, `fig_holdout_splits` and `tex_tables_v2`, and keeps the earlier functions unchanged).
* Figures (PDF+PNG): `fig_swebench_leaderboard_certified` (new version: shaded span from the last record, 5 Dec 2025, to the latest submission, 1 Sep 2026), `fig_swebench_mini_board` (new), `fig_swebench_holdout_splits` (new). `fig_swebench_certifiable_fraction`, `fig_swebench_width_heterogeneity` and `fig_cluster_bit_frontier` are unchanged because their inputs are identical.
* Tables: `tab_swebench_mini_board.tex` and `tab_swebench_holdout_splits.tex` (new). The four existing tables are unchanged.
* Patch note: `manuscript_patch_data.md`.
