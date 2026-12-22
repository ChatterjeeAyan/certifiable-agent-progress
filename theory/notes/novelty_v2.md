# Novelty v2: what the new theory adds beyond the three closest papers

Theorem numbers below are taken from the arXiv PDFs downloaded on 2 Dec 2026:
- **BRW**: Bertran, Roth & Wu, arXiv:2606.11045 (`bertran2026fits`).
- **REUSE**: Sun, Zeng, She & Wang, arXiv:2609.33180 (`sun2026reuse`).
- **AD**: Allouah & Duchi, arXiv:2609.32109 (`allouah2026reusable`).

Our numbering follows `theory_v2.md`. In the LaTeX files:
- Thm A.1–A.3 = `thm:A1`–`thm:A3`, Cor A.4 = `cor:alloc`, main-text `thm:twolevel`;
- Thm B.1 = `thm:B1`, main-text `thm:sharp`;
- Thm C.1 = `thm:C1`, Cor C.2 = `cor:hier`, main-text `thm:bmsel`;
- Prop C.4 = `prop:splitdom`.

## Shared baseline of the three papers

All three model the evaluation set as i.i.d. draws from one population:
- **BRW:** Thm 1 is the Dwork et al. description-length bound for a finite description set with a fixed decoder. Cor 2 is the token-budget output compression bound, with $|M|\le|V|^{B+1}$. Cor 3 is the one-bit Ladder bound with $N_j=\binom{T_{\max}-1}{j-1}$. Cor 4 is its kl-inverse version for Bernoulli metrics.
- **REUSE:** Assumption 1 requires an independent evaluation set of i.i.d. items, and Assumption 2 decision-only feedback. Thm 1 gives simultaneous validity of promotions and a cumulative certificate. Prop 1 gives a minimum detectable improvement $\sqrt{2dL/n}$, where $d$ is the disagreement probability. Lemmas A1–A2 are paired LCBs, including an exact paired test on $\{-1,0,1\}$. Thms A1–A3 are lower bounds for threshold gates.
- **AD:** Defs 2.2–2.3 define weighted-leaderboard and frontier-value validity for $S\sim P^n$. Thms 3.4 and 3.6 are lower bounds (frontier capacity; winner-only). Thms 3.8–3.9 give Frontier Ladder and dimension-free fallback validity. Thm 1.1 and Cor 3.10 give the phase transition in $n^\star$.

None of the three defines a population of environments, separates a task-level from an environment-level estimand, or has a lower bound in which clustering enters.

## A. Two-level clustered rates (Thms A.1–A.3, Cor A.4)

**New relative to BRW.** BRW's Thm 1 and Cor 2–4 bound deviations at rate $\sqrt{\log(|M|/\delta)/n}$ for $n$ i.i.d. validation points; their Cor 4 refines Hoeffding to kl. They give no lower bound and no notion of clusters. We add three things:
1. A matching upper and lower bound pair, Thm A.1(b,c) and Thm A.2, for an environment-level estimand under two-stage sampling. The variance term $\sigma^2D_{\rm eff}/N$, with $D_{\rm eff}=1+(m-1)\rho$, appears in both, with explicit constants: $C_{1/2}=2$, giving a gap of 2 in the leading constant at $p=\frac12$.
2. A task-level certificate, Thm A.1(a), and lower bound, Thm A.3, whose variance factor is $1-\rho$. Their Cor 4, like our Thm 1, does not adapt to it.
3. Allocation consequences, Cor A.4(iv). Tasks help only until $m\approx(1-\rho)/\rho$, and the additive $b/n$ term responds only to environments.

Applied to their setting, a dataset of many examples drawn from a few sources, our result says that their $n$ should be replaced by $N/D_{\rm eff}$ for a source-level claim.

**New relative to REUSE.** REUSE's Prop 1 is variance-adaptive through the disagreement probability $d$, and its Thms A1–A3 are lower bounds for *threshold gates*, i.e. for promotion rules of a specific form. Our Thm A.2 lower bound applies to *every* $\delta$-valid certifier. It is stated in terms of the cluster design ($n,m,\rho$), not the paired disagreement rate. REUSE's i.i.d. Assumption 1 is exactly what fails when tasks share repositories. Our Fig. A(c) shows the consequence: a task-level bound read as an environment-level claim covers as little as 13% under adaptive selection.

**New relative to AD.** AD's lower bounds (Thms 3.4, 3.6) concern the dependence on the number of submissions $k$ and criteria $d$ for i.i.d. samples. Ours concern dependence on the sampling design at a fixed bit budget. The two are complementary, and none of AD's results involves $\rho$, $m$, or a second sampling stage.

**What is not new.** The design effect is classical survey sampling (Kish; Cochran, 1977), and empirical Bernstein is Maurer & Pontil (2009). The novelty is the minimax pairing under adaptive selection with a description-length budget, and the separation of the two estimands. The additive $\Omega(b/n)$ term is proved only for Occam-type, $D$-measurable certificates (**FLAG 2**).

## B. Exact repository-level budget (Thm B.1, Cor B.2)

**New relative to BRW.** BRW has no impossibility or sharpness result; its guarantees are upper bounds only.

**New relative to REUSE.** REUSE's Lemma A2 is an exact paired test for i.i.d. items in $\{-1,0,+1\}$, and its Thms A1–A3 show that thresholds below $\ln(tK)$ fail. Our Thm B.1 differs in four ways:
- (i) It concerns the *mean* of bounded cluster-level differences, not ternary items.
- (ii) It identifies the exact certifiable budget $n\log_2(1+\varepsilon)-\log_2(1/\delta)$ at constant gain, for *every* certificate measurable in the per-environment differences, including randomized and non-monotone ones.
- (iii) It exhibits the attaining certificate: the product (Kelly) bound, valid by Markov's inequality on a mean-one product.
- (iv) Cor B.2 shows that the sign/majority estimand and the mean estimand separate exactly at the threshold.

The closest REUSE statement, Thm A2, is a lower bound on threshold parameters for a gate class, not a converse over all certificates.

**New relative to AD.** AD has no counterpart. Their lower bounds use packing over submissions and criteria; ours uses a two-point mixture over environment types in which the null is exactly $\Delta_{\rm env}=0$.

**What is not new.** Product and betting e-values are standard (Ville; Waudby-Smith & Ramdas, `waudbysmith2020betting`). The novelty is the exact bit budget and the converse that makes Prop. 1 an equality. Prop. 1 is also strengthened from top-monotone certificates to all $D$-measurable ones. The heterogeneous-gain gap is open (**FLAG 3**).

## C. Certification-aware search (Thm C.1, Cor C.2, Thm C.3, Prop C.4)

**New relative to BRW.**
- BRW's Cor 2 is the special case $\pi=\mathrm{Unif}(V^{\le B})$, and their Cor 3–4 (Ladder) the special case of a transcript code restricted to checkpoints. Both are recovered by Cor C.2.
- BRW write that a sharper analysis could replace $(B+1)\ln|V|$ by $-\ln p_{\rm LM}(m)$, but that how to construct such a prior for agent-written strategy prompts "remains an open question". Cor C.2 gives a construction: an LLM-likelihood prior over diffs from a pre-registered default scaffold, mixed with a knob grid and a ladder code. The bound is never more than $\log_2(1/\lambda_i)$ bits worse than any single component, for every hypothesis simultaneously.
- BRW select by the Ladder rule, or by the best score, and then bound. They have no oracle inequality. Thm C.1(b,c) shows that bound-maximizing selection's certified value is within the per-hypothesis penalty $\mathrm{Pen}_N(\mu(h),b(h))$ of every visited hypothesis, uniformly over an adaptively generated visited set. Thm C.1(d) shows that select-then-certify can lose $\Omega(\sqrt{B/N})$.

**New relative to REUSE.** REUSE's Thm 1 gives validity of each promotion and a cumulative certificate, with a budget allocated across rounds and histories. Prop 1 gives detection thresholds for a fixed candidate pair. REUSE does not compare candidates of different description lengths, and has no oracle inequality relative to the best candidate. It also does not analyze the split between search data and certification data. Prop C.4 proves that, in guarantee terms, full-sample bound-maximization under a prior that includes the selection code dominates any split, and gives the guarantee-optimal split $\rho^*$ when a split is mandated. Thm C.3 allows the certification prior to depend on the search split, which interpolates between holdout ($r=1$) and full reuse.

**New relative to AD.** AD's Thms 3.8–3.9 bound the accuracy of released best-so-far values, and Thm 1.1 characterizes the sample size $n^\star$. Neither prices hypotheses by description length, nor addresses which hypothesis a developer should select to maximize a certified value.

**What is not new.** The validity part of Thm C.1(a), the union bound over a countable prior, and mixture priors are standard (Occam / Blumer et al.; Langford, 2005). Structural risk minimization is the classical form of bound-minimizing selection. The novelty is the oracle inequality *for certified value* under data-dependent visited sets, the transcript code that subsumes BRW's Ladder, and the split dominance result.

## One-sentence novelty claims for the paper

1. *Clustered minimax rate.* We give the first matching upper and lower bounds for certifying adaptively selected systems when tasks are clustered in environments. The environment-level rate is $\Theta(\sqrt{\sigma^2D_{\rm eff}b/N}+b/n)$, and the task-level rate carries $1-\rho$; prior adaptive-reuse analyses, including BRW Thm 1/Cor 2–4, REUSE Assumption 1 and AD Def 2.2, assume i.i.d. items.
2. *Sharp repository limit.* The $n-\log_2(1/\delta)$ limit of Prop. 1 is attained by a product certificate, and at constant gain the exact budget is $n\log_2(1+\varepsilon)-\log_2(1/\delta)$ for every certificate built from per-repository differences. No analogue exists in the three papers.
3. *Certification-aware search.* Bound-maximizing selection under a hierarchical prior has an oracle inequality for the certified value. It contains BRW's token-budget and Ladder bounds as special cases and answers their open question on LM-likelihood priors. Once the search code is in the prior, it dominates any search/certification split in guarantee.

## Overlap risks a reviewer may raise

- Theorem A.1(b) is a direct application of Maurer & Pontil. Only (a), the power statements (c)–(d), and the lower bounds are new.
- Cor C.2's transcript code is an Occam restatement of the Ladder argument (Blum & Hardt, 2015, `blum2015ladder`). Present it as unification, not as a new mechanism.
- REUSE Prop 1's $\sqrt{2dL/n}$ is already variance-adaptive at the item level. Our contribution is the cluster level, not variance adaptivity per se.
