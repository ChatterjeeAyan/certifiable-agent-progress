# SWE-bench robustness analyses: summary and manuscript replacements (3 Dec 2026)

Data: `SWE-bench/experiments` at commit `40f164d5` (same as the paper). I re-cloned it and rebuilt it with `build_swebench_data.py`. The rebuild reproduces `swebench_tidy.parquet` exactly (115,900 rows) and reproduces the `status` column of `swebench_submissions.csv`. All counts below come from `robustness.csv`, `loro_summary.csv`, `jump_repo_signs.csv`, `independent_bounds_check.csv` and `multilingual_count.md`.

## 1. Results

**Headline robustness (Table `tab:swebench-robustness`, file `robustness_table.tex`).** In every variant, no record jump is certifiable at the repository level. On the Verified all-submissions board:
- **Baseline.** 32 record jumps. Certifiable with the exact paired bound: 3 at b=0, 1 at b=8, 0 at b=16. Certified chain: 9/6/4. All of this is reproduced.
- **Exclusion rules do not matter.**
  - Adding the two metadata-inconsistent directories with their per-instance files as filed (51/500 and 0/500) changes nothing.
  - Adding all nine excluded directories at their reported rates changes nothing either, for every joint outcome table consistent with the reported counts. None of the nine would have been a record: their reported rates are 9.06–72.8%, and the record before each of their dates was higher. The only one whose count exceeds the certified leader at the time is gpt-5-2-codex (364/500, b=16, leader 350). Its paired bound is negative for every joint table (−0.172 to −0.024), so the certified chain stays 9/6/4.
- **Single-attempt only** (88 submissions): 12 jumps; 5/4/1 certifiable at b=0/8/16; betting 5/4/2; chain 7/5/3. This reproduces the second review.
  - Random subsets of 88 of the 173 submissions (5,000 draws) give 22.6 jumps on average (95% range 18–27). Of these, 3.96 are certifiable at b=0 (2–6), 1.53 at b=8 (1–3) and 0.74 at b=16 (0–2).
  - So the single-attempt subset has **unusually few record jumps** (P(≤12) < 1/5000) and a typical number of certifiable ones at b=0 (P(≥5) = 0.32). Its higher certifiable *fraction* (42% vs 9%) comes mostly from removing near-tied records. At b=8 its 4 certifiable jumps are unusual (P(≥4) = 0.0008).
- **Multiple attempts only** (84): 25 jumps; 3/1/1.
- **checked: true** (53): 16 jumps; 5/2/1. **Not checked** (120): 26 jumps; 1/0/0.
- **Open-weight model + open scaffold** (35): 9 jumps; 4/1/0. **Open scaffold, any model** (109): 17 jumps; 6/1/0.
- **Leave one repository out** (12 audits): 24–35 jumps. Certifiable at b=0: 3 in 11 audits, and 1 without django (231 tasks). At b=8: 0–1. At b=16: 0. Chain: 7–10, 4–6 and 3–5 steps. Repository level: 0 certifiable jumps in every audit, and a 1-step chain in every audit.

**mini-SWE-agent board.**
- Unchanged when the two inconsistent files are included as filed: 6 records; 1/1/1 certifiable; chain 3/2/2.
- If the nine excluded directories enter at their reported rates, Claude 3.7 Sonnet (52.8%, 20 Jul 2025) becomes an additional record, giving 7 records. Certifiable: 2 at b=0, and 1–2 at b=8 and b=16 (worst–best over joint tables). No record is certifiable at the repository level on the 5 jumps where that can be evaluated. The certified chain is not determined in this case: Claude 3.7 Sonnet becomes a certified step for every imputation (bound 0.235–0.270 at b=0), and later steps depend on its unknown per-instance outcomes.

**Repository heterogeneity (32 Verified jumps).**
- In 11 of the 32 jumps, the new record has a lower mean over repositories than the record it replaced.
- In 31 of the 32, the new record is worse on at least one repository (median 3 of 12). None improves on all 12.
- The product-certificate capital is at most 2.24 bits, against the 4.32 bits needed at b=0.
- The paired-difference design effect has median 0.91 (range 0.34–2.53). Clustering changes the estimand much more than it changes the precision of task-level comparisons.
- Repositories needed under a constant per-repository gain ε (Thm B.1, δ=0.05), from `repos_required_constant_gain.csv`:

| ε | b=0 | b=8 | b=16 |
|---|---|---|---|
| 0.05 | 62 | 176 | 289 |
| 0.10 | 32 | 90 | 148 |
| 0.20 | 17 | 47 | 78 |

**Multilingual.** 41 repositories. The official HF test split (300 instances, the same id set as the leaderboard files) has 41 distinct values in its `repo` column. "42" appears only in upstream prose. No number in the paper changes (`multilingual_count.md`).

**Independent re-run** (`independent_bounds_check.md/.csv`).
- *Betting bounds.* The new implementation matches the stored values exactly at the grid level: 290 jump rows, 58 chain steps and 1,355 per-submission values.
- *Grid caveat.* The refined (conservative) bounds confirm all 58 chain steps. The four "provisional" steps have refined bounds of 0.00026–0.0017, all positive.
- *New issue.* The Verified betting count at b=0 is ordering-sensitive. It is 4 with the stored 20-ordering seed, and 3 with seeds 1–3 and with 1,000 orderings. The jump that changes is `20250430_zencoder_ai`.
- *The 0.01583 cell.* The exact probability is 2⁻⁶ = 0.015625 = α. The stored value is reproduced exactly from the stored random stream, so it is a +2.31 s.e. Monte Carlo draw. Over the 3 non-degenerate cells, χ²₃ = 6.65 (p = 0.084). Ten fresh streams pool to 0.015633.
- *Coverage checks.* The product-LCB coverage agrees on all 24 instances. The betting LCB is valid on 32 new instances. Sim A1 agrees across 45×6 cells (standardized differences have mean 0.08 and s.d. 1.04). The one extreme value, naive coverage 0.614, is a −2.9 s.e. draw; with 20,000 replications it is 0.658 (stored code) and 0.659 (independent code).

## 2. Replacement sentences — main.tex

**(M1) §SWE-bench, "State-of-the-art jumps" bullet.**
Old: `3 (9\%) are certifiable at the task level with the exact paired bound at $b=0$ and 4 (12.5\%) with betting; 1 (3\%) at $b=8$; none at $b\ge16$.`
New: `3 (9\%) are certifiable at the task level with the exact paired bound at $b=0$, and 3 or 4 with betting, depending on the random orderings over which the betting capital is averaged (3 with 1{,}000 orderings); 1 (3\%) at $b=8$; none at $b\ge16$.`

**(M2) Same bullet: add at the end, before `On Lite, ...`.**
`These counts do not depend on the exclusion rules: re-admitting the nine excluded directories, either with their per-instance files or at their reported rates under any consistent joint outcome table, leaves the record sequence, every count and the certified chain unchanged. On the 88 single-attempt submissions there are 12 jumps, of which 5, 4 and 1 are certifiable at $b=0,8,16$. The higher fraction reflects mainly fewer near-tied records: random subsets of 88 submissions have 22.6 jumps on average, 4.0 of them certifiable at $b=0$ (\cref{tab:swebench-robustness}).`

**(M3) After the bold repository-level sentence.**
`This holds in every sensitivity analysis of \cref{tab:swebench-robustness}: single-attempt, checked, unchecked and open-source subsets, alternative exclusion rules, and each of the 12 leave-one-repository-out audits.`

**(M4) §Limitations, Assumptions.**
Old: `We cannot verify (A1)--(A2) for public submissions (84 of 173 Verified submissions use two or more attempts), contamination is not addressed, and leaderboard bit budgets count public submissions only.`
New: `We cannot verify (A1)--(A2) for public submissions (84 of 173 Verified submissions use two or more attempts); restricting to single-attempt submissions changes the task-level counts but not the repository-level conclusion (\cref{tab:swebench-robustness}). Contamination is not addressed, and leaderboard bit budgets count public submissions only.`
Then insert the main-text paragraph `\paragraph{Curation and exchangeability.}` from `curation_paragraph.tex`, either here or at the end of the SWE-bench section. If space is short, use its first five sentences plus the sign-consistency sentence.

**(M5) §Limitations, Data.**
Old: `and Multilingual has 41 distinct repositories in the parsed data (42 upstream). The betting bound is evaluated on a grid and may be optimistic by one grid step ($\le0.002$), which affects four betting steps of the certified chain (\cref{app:retro}).`
New: `and Multilingual has 41 distinct repositories (upstream descriptions say 42, but the released test split has 41). The betting bound averages the capital over random orderings, which changes one Verified betting count at $b=0$; a grid-free recomputation confirms every betting step of the certified chain (\cref{app:retro}).`

## 3. Replacement sentences — appendix.tex

**(A1) Paragraph "Betting bound" (App. retro).** Replace from `Because the true mean need not lie on the grid` to the end of the paragraph with:
`The grid value is the smallest non-rejected grid point and can exceed the exact bound by one grid step. An independent re-implementation, which does not share code with the original, reproduces every stored value exactly (290 jump comparisons, 58 chain steps, 1{,}355 per-submission bounds). It also refines the grid inside the bracketing cell to resolution $10^{-6}$ and reports the largest rejected point, which is conservative. All 58 certified-chain betting steps remain positive; the four smallest have refined bounds of $0.00026$--$0.0017$. Averaging over 20 random orderings makes the capital itself random. For one Verified jump (\texttt{20250430\_zencoder\_ai}) the $b=0$ bound is $+0.003$ under the orderings used in the tables but negative under three other seeds and with 1{,}000 orderings, so the Verified betting count at $b=0$ is 3 or 4. Counts at $b\ge8$ and all repository-level counts do not depend on the orderings. In simulation (32 instances), the miscoverage of the betting bound never exceeded $\alpha$.`

**(A2) Paragraph "Monte Carlo" (sharpness, after Remarks).** Replace the first sentence with:
`On the extremal instance at $(n,\varepsilon)=(6,1)$, $T_\otimes$ just inside the threshold certifies exactly when all six $D_j=+1$, an event of probability $2^{-6}=0.015625=\alpha$: the bound is attained with equality. The Monte Carlo estimate from $2\times10^6$ replications was $0.01583$ (s.e.\ $0.00009$; $+2.3$ s.e.), and ten independent streams of the same size give $0.01563$ in total. At $(8,0.5)$ the exact value is $(2/3)^8=0.03902=\alpha$, against a Monte Carlo estimate of $0.03889$.`
(Keep `It was $0$ at $b^*+0.25$. Across 24 Beta instances, the miscoverage of $L_\otimes$ never exceeded $\alpha$.`)

**(A3) Simulations, Coverage item.**
Old: `The naive bound covered as little as 0.614, and the task-level bound read as a bound on $\muenv$ as little as 0.13.`
New: `The naive bound covered as little as 0.66 (0.658, s.e.\ 0.003, with 20{,}000 replications in the worst setting), and the task-level bound read as a bound on $\muenv$ as little as 0.14.`

**(A4) Data paragraph, after `The parsed Multilingual data contain 300 tasks from 41 distinct repositories (largest: 17 tasks).`**
Add: `The official test split (\texttt{SWE-bench/SWE-bench\_Multilingual}) has the same 300 instance ids and 41 distinct values of its \texttt{repo} field; the figure of 42 repositories in upstream descriptions does not match the released data.`

**(A5) Theory addendum (`theory_v2.md`, §B Monte Carlo checks).** Replace `The bound is tight as stated.` with: `The exact false-certification probability at $(6,1)$ is $2^{-6}=\alpha$ and at $(8,0.5)$ it is $(2/3)^8=\alpha$, so the bound is attained with equality; the Monte Carlo deviations (+2.3 and −0.9 s.e.) are sampling noise (ten fresh streams: 0.015633).`

**(A6) New appendix material.** Insert `robustness_table.tex` (`\label{tab:swebench-robustness}`, a `table*`) after the 32-jump table, together with the appendix block of `curation_paragraph.tex` ("Curation: formal statement" and "Repository heterogeneity"). On the mini-SWE-agent paragraph add: `Re-admitting the excluded directories at their reported rates adds one record (Claude~3.7 Sonnet, 52.8\%, 20 July 2025); 2 of the resulting 7 records are certifiable at $b=0$ for every consistent joint outcome table.`

## 4. Notes for the author
* If you prefer stable betting counts to the stated caveat, recompute the betting columns with 1,000 orderings. Expect Verified b=0 to give 3 (12.5% → 9%) and Lite b=0 to give 3. `tab:fraction` and `fig:fraction` would then change for the `lb_bet` rows. I did not regenerate them.
* The single-attempt result at b=8 (4 certifiable jumps, versus 1.5 expected for a random subset of the same size) is a real feature of that subset and should not be presented as noise.
* `checked`, `os_model` and `os_system` are self-reported metadata tags. `checked` is missing for 17 submissions, which are counted as not checked.
