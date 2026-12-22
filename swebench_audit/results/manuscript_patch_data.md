# Manuscript patch: SWE-bench data refresh (2 Dec 2026)

Base files: `main.tex` (v8aa9e6e8), `appendix.tex` (v456bf72b), `references.bib` (v260e5fb8). Line numbers refer to those versions. Every replacement below matches exactly once.

**Outcome of the refresh.** The `main` branch of SWE-bench/experiments is still at `40f164d5` (last commit 3 Sep 2026), so no new submissions were added. All certification, SOTA, chain, paired and per-submission numbers reproduce exactly, and only the following change:
(i) the analysis window is stated as running to the latest public submission, with an explicit note that no record was set after December 2025;
(ii) the holdout percentages are now exact values under a documented seed;
(iii) the 2026 mini-SWE-agent step is added;
(iv) the snapshot date is updated.
Sources: `results_summary_v2.md`, `holdout_random_summary.csv`, `cert_chain.csv`, `cert_sota_jumps.csv`, `swebench_submissions.csv`.

---

## P1. Abstract (main.tex l. 69)

OLD
> Applied to 271 public SWE-bench submissions, these results show that 3 of the 32 improvements of the best SWE-bench Verified score between April 2024 and December 2025 are certifiable at the task level for a pre-specified pair of systems,

NEW
> Applied to 271 public SWE-bench submissions (through the latest public submission, September 2026), these results show that 3 of the 32 improvements of the best SWE-bench Verified score since April 2024 are certifiable at the task level for a pre-specified pair of systems,

(The rest of the sentence is unchanged. The last of the 32 improvements is dated 5 Dec 2025. P2 states this explicitly; the abstract does not need to.)

## P2. Introduction (main.tex l. 76)

OLD
> the best reported resolution rate rose from 4.4\% to 79.2\% through 32 strict improvements between April 2024 and December 2025, with a median improvement of 1.7 percentage points (\cref{sec:retro}).

NEW
> the best reported resolution rate rose from 4.4\% to 79.2\% through 32 strict improvements from April 2024 to the latest public submission (September 2026), with a median improvement of 1.7 percentage points; the last record was set in December 2025, and none of the 14 submissions dated 2026 exceeded it (\cref{sec:retro}).

## P3. Data paragraph (main.tex l. 211)

OLD
> We parsed per-instance results from the public SWE-bench experiments repository \citep{swebench2026experiments} (commit \texttt{40f164d5}, last commit 3 September 2026) for three splits (\cref{tab:data}).

NEW
> We parsed per-instance results from the public SWE-bench experiments repository \citep{swebench2026experiments} (commit \texttt{40f164d5}, the head of the main branch on 2 December 2026; last commit 3 September 2026) for three splits (\cref{tab:data}). Verified submissions are dated from 10 October 2023 to 1 September 2026, the latest public submission; 14 are dated 2026 (13 in February, 1 in September). Unmerged pull requests are not part of the public results and are not included.

## P4. State-of-the-art jumps bullet (main.tex l. 230)

OLD
> Of the 32 strict improvements of the best Verified score since April 2024, 3 (9\%) are certifiable

NEW
> Of the 32 strict improvements of the best Verified score since April 2024 (the last on 5 December 2025, when the record of 79.2\% was set; it was tied on 15 December 2025, and the best 2026 submission reached 76.8\%), 3 (9\%) are certifiable

## P5. Caption of \cref{fig:fraction} (main.tex l. 239)

OLD
> 32 state-of-the-art jumps since April 2024 (left),

NEW
> 32 state-of-the-art jumps from April 2024 to December 2025, the last record before the latest submission in September 2026 (left),

## P6. Certified chain paragraph: add the mini-SWE-agent board (main.tex l. 244)

OLD (last sentence of the paragraph)
> For a Verified jump to be certifiable, one must compare it with the leader a median of 3 steps earlier at $b=0$, 6 steps at $b=8$ and 8 steps at $b=16$.

NEW
> For a Verified jump to be certifiable, one must compare it with the leader a median of 3 steps earlier at $b=0$, 6 steps at $b=8$ and 8 steps at $b=16$. On the fixed-scaffold mini-SWE-agent board, 6 point-estimate records (July 2025 to February 2026) give 3, 2, 2, 1 and 1 certified steps at $b=0,8,16,32,64$ (\cref{tab:mini}, \cref{fig:mini}). The most recent step at $b=0$ is from 2026: on 17 February 2026, mini-SWE-agent~2.0 with Claude Opus~4.5 (76.8\%) certifiably improves on the certified leader from September 2025 (Claude Sonnet~4.5, 70.6\%), with a paired lower bound of $+1.8$ points. The 2026 record itself, $+2.4$ points over the previous record of 74.4\%, is not certifiable (lower bound $-1.6$ points).

## P7. Full sample versus holdout (main.tex l. 247)

OLD
> Averaged over 500 uniformly random splits, the median Clopper--Pearson certificate on the 250 held-out tasks is $51.2\%$, against $52.8\%$ for the full-sample certificate at $b=0$ and $48.6\%$ at $b=8$. The full-sample certificate is larger for about $78\%$, $13$--$14\%$ and $1\%$ of submissions at $b=0$, $8$ and $16$.

NEW
> Averaged over 500 uniformly random splits (fixed seed; \cref{tab:holdout}), the median Clopper--Pearson certificate on the 250 held-out tasks is $51.3\%$, against $52.8\%$ for the full-sample certificate at $b=0$ and $48.6\%$ at $b=8$. The full-sample certificate is larger for $77.6\%$, $12.7\%$ and $1.0\%$ of submissions at $b=0$, $8$ and $16$ (Monte Carlo standard errors $1.0$, $0.7$ and $0.1$ points).

OLD (sentence after "…preferable for most submissions.")
> The particular split matters, because a single split can move the comparison substantially.

NEW
> The particular split matters: across the 500 splits, the $b=0$ fraction ranges from $18.5\%$ to $99.4\%$ (central 95\%) and tracks how many submissions have an easier held-out half (\cref{fig:holdout}).

Footnote: no change. Recomputed values are 85.5% → 86%, +1.43 → +1.4, 50.9% → 51%, 1.7% → 2%. Optionally add "(254 held-out tasks)" after "hash-based split".

## P8. Appendix data paragraph (appendix.tex l. 345)

OLD
> commit \texttt{40f164d5b8f1d249bf95a6df8b74b577fd8e519d} (head on 30 November 2026; last commit 3 September 2026),

NEW
> commit \texttt{40f164d5b8f1d249bf95a6df8b74b577fd8e519d} (head of the main branch on 30 November and on 2 December 2026; last commit 3 September 2026; latest submissions 1 September 2026 on Verified, 2 September 2026 on Multilingual and 11 September 2025 on Lite; pull requests not merged into the main branch, 25 of them opened after the last commit, are not included),

## P9. Bibliography (references.bib, `swebench2026experiments`)

OLD
> howpublished = {\url{https://github.com/SWE-bench/experiments}, commit \texttt{40f164d5}},

NEW
> howpublished = {\url{https://github.com/SWE-bench/experiments}, commit \texttt{40f164d5}, accessed 2 December 2026},

## P10. Appendix: new tables and figures

Copy `tab_swebench_mini_board.tex` and `tab_swebench_holdout_splits.tex` to `tables/`. Insert the following after `\label{tab:jumps}` … `\end{table}` (appendix.tex l. 378):

```latex
\begin{table}[h]
\centering
\caption{mini-SWE-agent board on SWE-bench Verified (values in \%): the 6 point-estimate records (top) and the certified-chain steps whose baseline is the certified leader rather than the previous record (bottom). CP: exact discordant-pair lower bound. The chain at $b=0$ ends with the 17 February 2026 step from 70.6\% to 76.8\% (lower bound $+1.84$); that submission is not certifiable against the previous record (74.4\%).}
\label{tab:mini}
\scriptsize\setlength{\tabcolsep}{3pt}
\input{tables/tab_swebench_mini_board.tex}
\end{table}

\begin{figure}[h]
\centering
\includegraphics[width=0.95\textwidth]{{{artifact:art_b5bf635d-0fcd-4a3f-8484-cc3d35722af1}}}
\caption{mini-SWE-agent board (SWE-bench Verified, $\delta=0.05$): submissions (grey; open circles are directories excluded for missing or inconsistent per-instance files, plotted at their reported rate), running best point estimate, and greedy certified chains with the exact paired bound at $b=0,8,16$. The latest submission is from 1 September 2026.}
\label{fig:mini}
\end{figure}

\begin{table}[h]
\centering
\caption{Full sample versus pre-registered 50/50 holdout ($\delta=0.05$, Clopper--Pearson on both sides). ``500 random'': mean over 500 uniformly random partitions of the tasks, shared by all submissions (generator \texttt{numpy.random.default\_rng(20270122)}, one spawned child per split), with the central 95\% range over partitions in parentheses. ``SHA-256'': the single hash-based partition. $L_H$: holdout certificate at $b=0$; $L_F^{b=0}$: full-sample certificate at $b=0$; ``held-out easier'': percentage of submissions whose held-out success exceeds their full-sample success.}
\label{tab:holdout}
\scriptsize\setlength{\tabcolsep}{3pt}
\input{tables/tab_swebench_holdout_splits.tex}
\end{table}

\begin{figure}[h]
\centering
\includegraphics[width=0.95\textwidth]{{{artifact:art_05c08920-369e-4a62-982f-c131152864dd}}}
\caption{Full sample versus 50/50 holdout over 500 random splits of SWE-bench Verified (173 submissions). Left: for each split, the percentage of submissions for which the full-sample certificate at $b\in\{0,8,16\}$ exceeds the holdout certificate, against the percentage whose held-out half is easier; stars mark the SHA-256 split. Right: the same percentages; bars mark means over splits (77.6, 12.7, 1.0).}
\label{fig:holdout}
\end{figure}
```

`fig:leaderboard` (appendix l. 350) already embeds `art_a6d4a628-…`, which now has a new version with the post-December-2025 span shaded. Caption, NEW (append):
> The shaded span runs from the last record (5 December 2025; tied 15 December 2025) to the latest public submission (1 September 2026); none of the 14 submissions dated 2026 set a record.

## Numbers that do NOT change (verified, do not edit)

173/84/14 parsed; 182 directories (7 + 2 excluded); 32 jumps; 4.4% → 79.2%; median jump 1.7; 3 (9%)/4 (12.5%) at b=0, 1 (3%) at b=8, 0 at b ≥ 16; median distances 5.1/9.6; Lite 2/17; Multilingual 0/3 (CP), 1/3 (betting); same-model 205 pairs (24 models): 65/38/21/9/1% (CP) and 14/5/3/0/0% (kl); Lite 192 pairs: 46/23/7/1/0%; mini-SWE-agent adjacent pairs 38: 11/3/3/0/0%; chain 9/6/4/3/2; repository-level chain RAG+Claude 2 → Gru (lb 0.016); look-back 3/6/8; leader certificates 76.0/69.3/52.4/30.2; median gaps 3.6/10.7/19.4/35.7; leader $\hat\mu_{env}$ 74.1%; deff 1.85/2.27/1.12; median full-sample CP 52.8% (b=0) and 48.6% (b=8); attempts tags 84 (82 + 2); Multilingual n = 41 (36.7 bits); log2 182 ≈ 7.51; 7.68-bit bound. All tables in `tables/tab_swebench_{data,certifiable_fraction,certified_chain,verified_sota_jumps}.tex` are byte-identical.
