# Generalization theory and bounds for in-context learning, chain-of-thought reasoning, and length/compositional generalization in transformers and LLMs

*Slice: "ICL and reasoning" of the report "Generalization bounds for LLMs and agents". Compiled 30 Nov 2026.*

**How to read these notes.** Each result is tagged:
- **[T]** proven theorem (in a stated, usually stylized, model);
- **[E]** an empirically evaluated bound value (actual numbers computed on real models or data);
- **[C]** a conjecture, heuristic, or empirical regularity with no proof.

Titles, authors, and dates for every arXiv id below were retrieved from the arXiv API in this session. Bound statements marked "(from PDF)" were extracted from the arXiv PDF full text. Venues are given only where a retrieved source states them; otherwise they are marked "venue not re-verified".

**Main conclusion for the report writer.** Almost every *proven* ICL generalization bound covers a stylized setting: linear or linearized attention, linear or near-linear regression tasks, Gaussian priors, or idealized ERM over a norm-bounded transformer class. None of them certifies the in-context behaviour of a deployed pretrained LLM. The only *non-vacuous numerical* certificates in this slice treat the prompt (or the prompt-selection pipeline) as the hypothesis and keep the foundation model frozen. CoT sample-complexity theory moved fastest in 2025–2026. The headline is that **with CoT supervision, the sample complexity of a time-invariant autoregressive learner can be made independent of the chain length T**, and in 2026 this was shown to be optimal. End-to-end (answer-only) supervision can cost anywhere from O(1) to Θ(T) in T. These are PAC/combinatorial results. Nobody has evaluated them numerically on an LLM.

---

## Q1. In-context learning (ICL) generalization bounds

### Takeaway
ICL theory gives three kinds of provable guarantee. (i) Multitask/meta-learning excess-risk bounds for pretraining a transformer, which scale like $\sqrt{\text{complexity}/(nT)}$ in prompt length *n* and number of pretraining tasks *T* (Li et al. 2023 via algorithmic stability; Bai et al. 2023 via covering of norm-bounded transformers). (ii) Exact or near-exact risk characterizations for one-layer linear attention on linear regression (Zhang–Frei–Bartlett; Wu et al.), showing $O(1/M)+O(1/N^2)$ in-context risk and a *dimension-free* task-complexity bound $\tilde O(D_{\rm eff}/T)$. (iii) Bayesian/PAC learnability under latent-mixture pretraining distributions (Xie et al.; Wies et al.). 2024–2026 work extends these to mixtures, nonparametric (Besov) tasks, RAG, OOD subspace shifts, and adaptively chosen contexts. Only the last of these gives non-vacuous numbers on real LLMs.

### Cited Findings

**Foundational empirical setup [E/C]**
- Garg, Tsipras, Liang, Valiant (2022), arXiv:2208.01066. They show empirically that standard transformers trained from scratch can in-context learn unseen linear functions "with performance comparable to the optimal least squares estimator", including under some distribution shift. This is not a bound; it is the testbed most later theorems formalize. — [arXiv:2208.01066](https://arxiv.org/abs/2208.01066)
- Akyürek, Schuurmans, Andreas, Ma (2022), arXiv:2211.15661. **[T]** They prove by construction that transformers can implement gradient descent and closed-form ridge regression for linear models. **[E]** Trained in-context learners closely match GD/ridge/least-squares predictors and "transition between different predictors as transformer depth and dataset noise vary". This is an expressivity/behavioural result, not a generalization bound. — [arXiv:2211.15661](https://arxiv.org/abs/2211.15661)

**Stability-based multitask bound: Li, Ildiz, Papailiopoulos, Oymak (2023), arXiv:2301.07067 [T]**
- ICL is formalized as *algorithm learning*: the transformer implicitly builds a hypothesis at inference time. Generalization bounds are given for i.i.d. prompts and for dynamical-system trajectories, and "the crux of our analysis is relating the excess risk to the stability of the algorithm implemented by the transformer." — [arXiv:2301.07067](https://arxiv.org/abs/2301.07067)
- Stability lemma (Thm 3.2, from PDF). Take a D-layer softmax transformer with $\|V\|\le1$, $\|W\|\le\Gamma/2$, ReLU MLPs with $\|M\|\le1$, and inputs in the unit ball. Changing one in-context example changes the output by
  $$|\mathrm{TF}(x_{\rm prompt}^{(m)})-\mathrm{TF}(x'^{(m)}_{\rm prompt})|\le \tfrac{2}{2m-1}\big((1+\Gamma)e^{\Gamma}\big)^{D},$$
  so for an L-Lipschitz loss the stability constant is $K=2L((1+\Gamma)e^\Gamma)^D$. The authors note that the depth dependence is exponential. — [arXiv:2301.07067](https://arxiv.org/abs/2301.07067)
- Main MTL bound (Thm 3.5, from PDF). Assume K-stability over T tasks and an L-Lipschitz loss with values in [0,1]. With probability ≥ 1−2δ,
  $$R_{\rm MTL}(\widehat{\rm Alg})\le\inf_{\varepsilon>0}\Big\{4L\varepsilon+2(1+K\log n)\sqrt{\tfrac{\log(\mathcal N(\mathcal A,\rho,\varepsilon)/\delta)}{c\,nT}}\Big\}.$$
  A chaining version is also given. For Lipschitz architectures, $\log\mathcal N\sim\dim(\mathcal A)\log(1/\varepsilon)$, which gives excess risk $\tilde O(\sqrt{\dim(\mathcal A)/(nT)})$. Here n is the number of in-context examples per prompt, T the number of pretraining tasks, and $\dim(\mathcal A)$ the number of trainable weights. Assumptions: i.i.d. tasks, i.i.d. or mixing prompts, bounded Lipschitz loss. No numerical bound value on a real model is reported. **Inferred:** with a raw parameter count it would be vacuous for LLMs. — [arXiv:2301.07067](https://arxiv.org/abs/2301.07067)
- For unseen tasks, the paper identifies "an inductive bias phenomenon in which the transfer learning risk is governed by the task complexity and the number of MTL tasks." — [arXiv:2301.07067](https://arxiv.org/abs/2301.07067)

**Transformers as statisticians: Bai, Chen, Wang, Xiong, Mei (2023), arXiv:2306.04637 [T]**
- They construct transformers that implement least squares, ridge, Lasso, GLMs, and GD on two-layer nets in context "with near-optimal predictive power". These constructions "admit mild size bounds, and can be learned with polynomially many pretraining sequences". A single transformer can also do *in-context algorithm selection*. — [arXiv:2306.04637](https://arxiv.org/abs/2306.04637)
- Pretraining generalization (Thm 20, from PDF). Over n pretraining ICL instances, with probability ≥ 1−ξ the TF-ERM solution satisfies
  $$L_{\rm icl}(\hat\theta)\le\inf_{\theta\in\Theta_{L,M,D',B}}L_{\rm icl}(\theta)+O\Big(B_y^2\sqrt{\tfrac{L^2(MD^2+DD')\iota+\log(1/\xi)}{n}}\Big).$$
  Here L is the number of layers, M the heads, D the hidden dimension, D′ the MLP width, B the norm bound, and ι a log factor. The comparator term is then made small using the explicit constructions, which gives end-to-end ICL guarantees for, e.g., linear regression competing with $w^\star_P$. This is a uniform-convergence/covering bound and is stylized. — [arXiv:2306.04637](https://arxiv.org/abs/2306.04637)

**Trained linear self-attention: Zhang, Frei, Bartlett (2023), arXiv:2306.09927 [T]**
- For one linear self-attention (LSA) layer trained by gradient flow on linear regression tasks, gradient flow from a suitable random initialization reaches a global minimum despite non-convexity. At that minimum the model is "competitive with the best linear predictor over the test prompt distribution". — [arXiv:2306.09927](https://arxiv.org/abs/2306.09927)
- Exact risk (Thm 4.2, from PDF). Take a test prompt of length M, training prompt length N, $x\sim\mathcal N(0,\Lambda)$, and $\Gamma=\Lambda+\tfrac1N\Lambda+\tfrac1N{\rm tr}(\Lambda)I$. Then
  $$\mathbb E(\hat y_{\rm q}-y_{\rm q})^2=\min_w\mathbb E(\langle w,x_{\rm q}\rangle-y_{\rm q})^2+\tfrac1M{\rm tr}(\Sigma\Gamma^{-2}\Lambda)+\tfrac1{N^2}[\cdots].$$
  For Gaussian $w\sim\mathcal N(0,I_d)$ this gives $\le \frac{(d+1){\rm tr}(\Lambda)}{M}+\frac{(1+2d+d^2\kappa){\rm tr}(\Lambda)}{N^2}$, where κ is the condition number of Λ. That is, $O(1/M)+O(1/N^2)$, and the error grows with d and κ. — [arXiv:2306.09927](https://arxiv.org/abs/2306.09927)
- The paper also characterizes robustness to several distribution shifts (task, covariate, prompt length). — [arXiv:2306.09927](https://arxiv.org/abs/2306.09927)

**How many pretraining tasks? Wu, Zou, Chen, Braverman, Gu, Bartlett (2023), arXiv:2310.08391, ICLR 2024 [T]**
- Setting: a linearly parameterized single-layer linear attention model, linear regression with a Gaussian prior. They prove "effective pretraining only requires a small number of independent tasks". The pretrained model nearly matches the Bayes-optimal algorithm (optimally tuned ridge) on unseen tasks at fixed context length. — [arXiv:2310.08391](https://arxiv.org/abs/2310.08391)
- Task-complexity bound (Thm 4.1, from PDF). After one-pass SGD over T tasks,
  $$\mathbb E\Delta_N(\Gamma_T)\lesssim\underbrace{\langle H\tilde H_N,(\textstyle\prod_t(I-\gamma_tH\tilde H_N)\Gamma^*_N)^2\rangle}_{\text{exp. decaying bias}}+(\psi^2{\rm tr}(H)+\sigma^2)\frac{D_{\rm eff}}{T_{\rm eff}}.$$
  Here $T_{\rm eff}=T/\log T$ and $D_{\rm eff}=\sum_{i,j}\min\{1,T_{\rm eff}^2\gamma_0^2\lambda_i^2\tilde\lambda_j^2\}$. Although the model has d² parameters, the bound is dimension-free (it depends on spectrum, not on d). The paper says this is consistent with the empirical task-diversity threshold of Raventós et al. — [arXiv:2310.08391](https://arxiv.org/abs/2310.08391)
- Thm 5.3 (from PDF). When inference context length M ≈ pretraining length N, the pretrained attention matches optimally tuned ridge. When M and N differ substantially, it "might be suboptimal". This is a provable length-mismatch gap even in the linear model. — [arXiv:2310.08391](https://arxiv.org/abs/2310.08391)

**Task diversity threshold: Raventós, Paul, Chen, Ganguli (2023), arXiv:2306.15063 [E/C]**
- Empirical *task diversity threshold*. Below it, the transformer behaves like the Bayes estimator whose prior is the (finite) pretraining task set and fails on new tasks. Above it, the transformer "significantly outperforms this estimator", aligning with ridge regression (a Gaussian prior over all tasks). Linear regression only; no bound. — [arXiv:2306.15063](https://arxiv.org/abs/2306.15063)

**Bayesian and PAC frameworks [T]**
- Xie, Raghunathan, Liang, Ma (2021/2022), arXiv:2111.02080. ICL is modelled as implicit Bayesian inference of a latent document-level concept. The paper proves that ICL emerges "despite a distribution mismatch between prompts and pretraining data in a setting where the pretraining distribution is a mixture of HMMs". Synthetic GINC dataset. These are asymptotic consistency-type results, not finite-sample numerical bounds. — [arXiv:2111.02080](https://arxiv.org/abs/2111.02080)
- Wies, Levine, Shashua (2023), arXiv:2303.07895. They propose "a first-of-its-kind PAC based framework for in-context learnability" with "the first finite sample complexity results for the in-context learning setup". When pretraining is a mixture of latent tasks, those tasks are efficiently learnable in context. From the PDF (Thm 1): the number of in-context examples k needed for the prompt to recover a margin of Δ/2 is polynomial in $\log\frac1\delta,\log\frac1\epsilon,\log\frac1{c_1c_2c_3},\frac1{\Delta_{\rm KL}}$ and T. The result holds even with randomly flipped labels. The pretraining error must be a constant factor (8×, per the PDF) smaller than the target ICL accuracy. — [arXiv:2303.07895](https://arxiv.org/abs/2303.07895)

**2024–2026 extensions [T unless noted]**
- Kim, Nakamaki, Suzuki (2024), arXiv:2408.12186, "Transformers are Minimax Optimal Nonparametric In-Context Learners". They derive approximation and generalization bounds for a deep network plus one linear attention layer pretrained on nonparametric regression tasks (Besov, piecewise γ-smooth). Trained transformers "achieve — and even improve upon — the minimax optimal estimation risk in context". Pretraining and in-context gaps are separated, and information-theoretic lower bounds are given in both the number of tasks and the number of in-context examples. — [arXiv:2408.12186](https://arxiv.org/abs/2408.12186)
- Jin, Balasubramanian, Lai (2024), arXiv:2410.14183. Mixture of linear regressions. There exists a transformer with prediction error $O(\sqrt{d/n})$ w.h.p. at high SNR, and the in-context excess risk is $O(L/\sqrt B)$ for two mixtures. Here B is the number of training prompts and L the number of attention layers, whose required size depends on SNR. — [arXiv:2410.14183](https://arxiv.org/abs/2410.14183)
- Kwon, Xu, Yaras, Balzano, Qu (2025; AISTATS 2026, PMLR 300), arXiv:2505.14808. Task vectors live in low-dimensional subspaces, and distribution shift is the angle between training and test subspaces. A model trained on a single subspace has OOD risk that is lower-bounded and "cannot be driven to zero". A model trained on a union of subspaces generalizes to any subspace in their span given long enough prompts. The authors suggest that apparent OOD generalization "may actually stem from the new task lying within the span of those encountered during training". — [arXiv:2505.14808](https://arxiv.org/abs/2505.14808); [PMLR v300](https://proceedings.mlr.press/v300/kwon26a.html); [Balzano lab news](https://web.eecs.umich.edu/~girasole/?page_id=164)
- Guo, Tao, Ming, Nowak, Liang (2025), arXiv:2506.03100. They claim "the first finite-sample generalization bound for RAG in in-context linear regression" with an exact bias–variance trade-off. Retrieved passages are treated as query-dependent noisy in-context examples. RAG has "an intrinsic ceiling on generalization error" that ICL does not. Experiments on NQ/TriviaQA are qualitative support, not a numerical bound evaluation. — [arXiv:2506.03100](https://arxiv.org/abs/2506.03100)
- Li & Long (Nov 2026), arXiv:2611.21251, "The Price of Choosing Examples: Context Overfitting in Adaptive ICL". **[T]** Prompt construction (retrieval, re-ranking, editing) is treated as adaptive data analysis. With *context capacity* κ (mutual information or approximate max-information between data store and final prompt transcript), any frozen ICL learner satisfies a context-generalization bound of order $\sqrt{\kappa/k}$, where k is the number of scored selected examples. A matching lower bound is given. **[E]** On Banking77 with 64 retrieval recipes, the certificates held in all 24,000 resampled selection events. With 64 (Qwen2.5-7B) or 128 (GPT-4.1-mini) reused validation queries, a Gibbs PAC-Bayes rule certified risk below zero-shot error in >99% of draws. *Very recent (two weeks old); not yet peer reviewed as far as I could tell.* — [arXiv:2611.21251](https://arxiv.org/abs/2611.21251)
- Other 2026 ICL-theory titles surfaced by arXiv search but **not read beyond the title**: "Nonparametric In-Context Learning under Growing Geometric Complexity: Minimax Optimality…" (arXiv:2609.31458); "What can linear attention learn from nonlinear teachers in-context?" (arXiv:2610.10761); "In-context Learning of Single-index Targets: Comparing Kernel and Feature Learners" (arXiv:2610.01712); "Theory on Attention Dynamics for Out-of-Distribution In-Context Learning" (arXiv:2609.36448). These indicate that the field is still in the linear/single-index/nonparametric-regression regime. — [arXiv search results](https://arxiv.org/abs/2609.31458)

### Inferences
- **Proven vs. stylized.** Every ICL bound found is for (a) linear or one-layer (linear) attention on regression or classification with Gaussian or mixture priors, or (b) ERM over norm- or covering-bounded transformer classes, whose complexity terms (dim(𝒜), $L^2(MD^2+DD')$) would be vacuous at LLM scale if evaluated. No paper in this slice reports a numerical ICL bound value for a pretrained LLM's in-context predictions on natural tasks. The exception is the frozen-learner certification of Li & Long (2026), which bounds the *selection* step, not pretraining.
- The $\sqrt{1/(nT)}$ rate (Li et al.) and the $D_{\rm eff}/T$ rate (Wu et al.) jointly formalize "task diversity" as a sample-size axis separate from tokens. Kwon et al. and Raventós et al. suggest that what transfers is the *span* or *prior* of pretraining tasks, not arbitrary novelty.
- Several results show a provable *context-length mismatch* penalty (Wu et al. Thm 5.3; Zhang–Frei–Bartlett's dependence on N and M). This connects ICL theory to length generalization (Q3).

### Gaps
- I did not find any primary source evaluating Li et al. 2023 or Bai et al. 2023 bounds numerically on a real LLM. Statements about vacuity at scale are my inference.
- Mroueh's ICL work named in the task brief was not located or verified in this session. I found no reliable source and did not include a claim.
- Venues for Li et al. 2023 (believed ICML 2023), Bai et al. (believed NeurIPS 2023), Xie et al. (believed ICLR 2022), Wies et al. (believed NeurIPS 2023), and Zhang–Frei–Bartlett (believed JMLR 2024) were not re-verified here.

---

## Q2. Chain-of-thought (CoT) sample complexity, learnability, and reasoning under RL

### Takeaway
CoT theory splits into expressivity results (CoT lets constant-depth transformers escape TC⁰/AC⁰; these are not generalization bounds) and statistical learnability results. The learnability line runs Malach 2023 → Joshi–Vardi–Block–Goel–Z. Li–Misiakiewicz–Srebro (COLT 2025) → Altabaa–Montasser–Lafferty 2025 → Hanneke–Mehalel–Moran 2026 → Z. Li 2026, Yang–Srebro–Li 2026, and Altabaa–Lafferty–Montasser 2026. It is now essentially settled in the realizable PAC model:
- **CoT-supervised learning of a time-invariant next-token generator has sample complexity $O((d+\log(1/\delta))/\varepsilon)$ independent of the chain length T**, where d is VC, Graph, or DS dimension of the base class.
- **End-to-end (answer-only) learning can cost anything from constant to linear in T.**

Gradient-based results (Kim & Suzuki, Wen et al.) show exponential-vs-polynomial separations for parity. For RL-trained reasoning (o1/R1-style RLVR), I found theory about optimization dynamics and curriculum sample complexity but **no generalization bound**. One prominent theory paper explicitly says its theorem "provides no guarantee for its generalization."

### Cited Findings

**Expressivity results (not generalization bounds) [T]**
- Feng, Zhang, Gu, Ye, He, Wang (2023), arXiv:2305.15408. Bounded-depth transformers cannot directly output answers to basic arithmetic or equation tasks "unless the model size grows super-polynomially". Constant-size autoregressive transformers can solve them, and dynamic programming problems, by generating CoT. — [arXiv:2305.15408](https://arxiv.org/abs/2305.15408)
- Z. Li, H. Liu, D. Zhou, T. Ma (2024), arXiv:2402.12875. Without CoT, constant-depth, constant-precision transformers are limited to AC⁰. "With T steps of CoT, constant-depth transformers using constant-bit precision and O(log n) embedding size can solve any problem solvable by boolean circuits of size T." — [arXiv:2402.12875](https://arxiv.org/abs/2402.12875)

**Statistical learnability of autoregressive CoT [T]**
- Malach (2023), arXiv:2309.06979. Even linear next-token predictors trained on CoT data "can approximate any function efficiently computed by a Turing machine". The paper introduces *length complexity* (the number of CoT tokens needed). Thm 3.3 (from PDF): if $\mathcal H_1,\dots,\mathcal H_T$ are PAC learnable with sample complexity m(ε,δ), then $\mathcal H_1\times\cdots\times\mathcal H_T$ is AR-learnable with m(ε/T, δ/T). This is a **time-dependent** formulation, with separate predictors per step, so cost grows with T. — [arXiv:2309.06979](https://arxiv.org/abs/2309.06979)
- Joshi, Vardi, Block, Goel, Z. Li, Misiakiewicz, Srebro (2025), arXiv:2503.07932, COLT 2025 (venue per Hanneke et al.'s abstract). They study prompt-to-answer maps obtained by iterating a fixed **time-invariant** generator f ∈ F for T steps, with the CoT observed or latent. "Time invariance allows for sample complexity that is independent of the length of the chain-of-thought." From the PDF, Table 1 gives sample complexities, up to $O(\log(1/(\varepsilon\delta))/\varepsilon)$ factors and tight up to log T:
  - $|F|$ finite: e2e and CoT both $\log|F|$. Thm 3.1: $m\le\frac2\varepsilon(\log|F|+\log\frac1\delta)$.
  - VCdim(F) finite: **e2e $T\cdot{\rm VC}(F)$; CoT ${\rm VC}(F)\log T$**. Thm 3.4: $m_{\rm CoT}=O\big(\varepsilon^{-1}({\rm VC}(F)\log T\log\varepsilon^{-1}+\log\delta^{-1})\big)$.
  - Littlestone dimension finite: both ${\rm Ldim}(F)\log T$.
  - Computation: CoT consistency is poly(n,T,d) when consistency for the base class is tractable; e2e is not necessarily tractable.

  They also give a simple base class with universal representability and tractable CoT learning, and note that "attention arises naturally". — [arXiv:2503.07932](https://arxiv.org/abs/2503.07932)
- Altabaa, Montasser, Lafferty (2025), arXiv:2505.15927, "CoT Information". They identify the mismatch between the CoT training risk and the end-to-end test risk and define the CoT information $\mathcal I^{\rm CoT}_{\mathcal D,h_\star}(\varepsilon;\mathcal H)$. The sample complexity for e2e error ε scales as $d/\mathcal I^{\rm CoT}_{\mathcal D,h_\star}(\varepsilon;\mathcal H)$, versus the standard $d/\varepsilon$, with matching information-theoretic lower bounds. — [arXiv:2505.15927](https://arxiv.org/abs/2505.15927)
- Hanneke, Mehalel, Moran (2026), arXiv:2604.12013. Within the Joshi et al. framework, they give "a nearly complete answer". **End-to-end:** "essentially any growth rate r(T) between constant and linear can arise as the sample complexity"; with Joshi et al.'s linear upper bound this is "an essentially complete characterization". **CoT:** "the sample complexity is independent of T". They resolve open questions from Joshi et al. — [arXiv:2604.12013](https://arxiv.org/abs/2604.12013)
- Zhiyuan Li (2026), arXiv:2607.07423. Realizable PAC, *exact-trace* loss (one wrong token makes the whole trace wrong). For every halting rule and every pointwise-halting local class H:
  $$n^{\varepsilon,\delta}_{\rm PAC}({\rm Roll}_{\rm halt}(H))=O\big(({\rm DSdim}(H)+\log(1/\delta))/\varepsilon\big),$$
  "with no dependence on rollout length". This is worst-case optimal. The proof uses a new "parity dimension" because DS dimension itself can increase under rollout. — [arXiv:2607.07423](https://arxiv.org/abs/2607.07423)
- Altabaa, Lafferty, Montasser (Nov 2026), arXiv:2611.21597. A bagging majority-vote of CoT-consistent generators achieves the **optimal** $O((d_{\rm VC}+\log(1/\delta))/\varepsilon)$ for binary tokens, independent of T. For finite Σ, the Graph dimension $d_G$ replaces VC, optimal up to log|Σ|. The ensemble size is $O(\log(T/\delta))$, and it can be distilled into a single generator using $n\log(nT)$ unlabeled prompts. — [arXiv:2611.21597](https://arxiv.org/abs/2611.21597)
- Yang, Srebro, Z. Li (2026), arXiv:2606.09731, "Tight Sample Complexity of Transformers". The VC dimension of depth-L transformers with W parameters and input length T is $O(LW\log(TW))$, with a near-matching lower bound $\Omega(LW\log(TW/L))$. Teacher-forced CoT learning has sample complexity $O(LW\log((T+T')W))$ (T′ = autoregressive steps), and any rule using CoT data needs $\Omega(LW\log((T+T')W/L))$. **Inferred:** this is the first tight *architecture-specific* parameter-counting CoT bound. Because it is linear in LW, it is vacuous for LLM-scale W unless effective, compressed W is used. — [arXiv:2606.09731](https://arxiv.org/abs/2606.09731)
- Balcan, Blum, Z. Li, Sharma (2025), arXiv:2505.22650. A PAC framework for *learning verifiers* of natural-language CoT (output Yes iff all steps are valid). It gives sample-complexity upper bounds for several verification goals, plus lower bounds and impossibility results for others without extra assumptions. — [arXiv:2505.22650](https://arxiv.org/abs/2505.22650)
- Wang, Dong, Lei (2026), arXiv:2603.00306. CoT is modelled as a Markov chain. When instances share a common step-wise transition kernel ("transition alignment"), CoT reduces *inference-time* sample complexity (fewer context trajectories needed). When transitions differ across steps the gain can vanish. — [arXiv:2603.00306](https://arxiv.org/abs/2603.00306)

**Gradient-based separations [T]**
- Kim & Suzuki (2024), arXiv:2410.08633, one-layer transformer on k-parity.
  1. Without intermediate supervision, any finite-precision gradient method "requires substantial iterations".
  2. With intermediate parities in the loss and teacher forcing, parity is learned "in one gradient update".
  3. Without teacher forcing, efficient learning is possible with augmented data for self-verification.

  — [arXiv:2410.08633](https://arxiv.org/abs/2410.08633)
- Wen, Zhang, Lin, J. Zhang (2024), arXiv:2410.05459. In a parity setup where expressiveness is sufficient, "with CoT, a transformer can learn the function within polynomial samples, whereas without CoT, the required sample size is exponential". CoT induces sparse sequential dependence and sparse attention. — [arXiv:2410.05459](https://arxiv.org/abs/2410.05459)
- Prystawski, Li, Goodman (2023), arXiv:2304.03843. They prove a "reasoning gap" in which reasoning through intermediate variables reduces bias, for an autoregressive density estimator trained on *local* samples from a chain-structured model. Experiments use Bayes nets with partial observation. — [arXiv:2304.03843](https://arxiv.org/abs/2304.03843)

**RL post-training for reasoning (o1/R1-style) [T for optimization/curriculum; no generalization bound found]**
- Bu, Huang, Han, Nitanda, Wong, Zhang (2025), arXiv:2511.07372. CoT is modelled as a state-conditioned autoregressive reasoning tree. RL fine-tuning with depth-increasing or hint-decreasing curricula achieves high accuracy with polynomial sample complexity, while the non-curriculum counterpart "encounters an exponential complexity bottleneck". Analogous guarantees are given for test-time scaling. — [arXiv:2511.07372](https://arxiv.org/abs/2511.07372)
- Wen et al. (2025), arXiv:2506.14245, "RLVR Implicitly Incentivizes Correct Reasoning in Base LLMs". They develop a theoretical framework in which GRPO-style RLVR favours correct CoTs, but state: "our theorem only explains the optimization process of RLVR but provides no guarantee for its generalization. We merely observe the generalization empirically." — [arXiv:2506.14245](https://arxiv.org/pdf/2506.14245)
- Empirical counterpoint [E]: Yue et al. (2025), arXiv:2504.13837, report "all reasoning paths in the RLVR model are already present in the base model". This frames RLVR as reweighting the base model's support rather than generalizing beyond it. This is relevant to any future bound, since it suggests the hypothesis class is effectively the base model's support. — [arXiv:2504.13837](https://arxiv.org/pdf/2504.13837)
- Related critiques surfaced only as titles in the references of arXiv:2510.27044 (not read): "The invisible leash: Why RLVR may not escape its origin" (arXiv:2507.14843) and "Spurious rewards: Rethinking training signals in RLVR" (arXiv:2506.10947). — [arXiv:2510.27044](https://arxiv.org/pdf/2510.27044)

### Inferences
- The 2025–2026 CoT learnability results are the cleanest *proven* generalization statements in this slice. They are combinatorial (VC, Graph, DS, Littlestone dimension), realizable, mostly noiseless, and assume the same generator is applied at every step. The T-independence for CoT supervision and the possibly Θ(T) cost for answer-only supervision give a formal argument for process supervision and distillation of reasoning traces over outcome-only training.
- For outcome-reward RL there is a theoretical vacuum: no PAC or PAC-Bayes generalization bound for RLVR-trained LLM reasoning was found. Curriculum results (Bu et al.) are sample-complexity statements in a stylized tree model.
- Yang–Srebro–Li's tight VC bound $\Theta(LW\log(TW))$ means parameter-counting CoT bounds cannot be non-vacuous for billion-parameter models. Non-vacuous CoT certificates would need compression or PAC-Bayes priors, which other slices cover for pretraining.

### Gaps
- No numerical evaluation of any CoT sample-complexity bound on an LLM was found.
- Agnostic or noisy-label versions of the T-independent CoT results were not checked. The abstracts state the realizable setting.
- Venues for Feng et al. (believed NeurIPS 2023), Z. Li et al. (believed ICLR 2024), Kim & Suzuki (believed ICLR 2025), Wen et al. 2024 (believed ICLR 2025), and Malach (believed ICML 2024) were not re-verified.

---

## Q3. Length generalization and compositional generalization theory

### Takeaway
Length generalization has one widely cited *conjecture* (RASP-L; Zhou et al. 2023) and a *theorem* that partially formalizes it (Huang et al. 2024). The theorem is an identifiability-in-the-limit result for causal transformers with learnable absolute position encodings under an idealized norm-regularized inference scheme, not a finite-sample bound. Abbe et al. give an implicit-bias theorem: min-degree interpolators on unseen Boolean inputs. Ahuja & Mansouri and Wiedemer et al. give sufficient conditions (limited capacity + training-support diversity, or compositional data-generating processes) for provable length or compositional generalization. All are exact-identification-style guarantees in stylized models. None comes with a numerical bound value.

### Cited Findings
- Zhou, Bradley, Littwin, Razin, Saremi, Susskind, Bengio, Nakkiran (2023), arXiv:2310.16028. **[C]** *RASP-Generalization Conjecture*: "Transformers tend to length generalize on a task if the task can be solved by a short RASP program which works for all input lengths". The authors say it "captures most known instances of length generalization on algorithmic tasks". **[E]** For counting, models trained on length ≥ 60 "exhibit near perfect length generalization up to length 150". Re-formatting tasks into RASP-L-expressible forms improves parity and addition. **[T]** They give an example where Abbe et al.'s min-degree-interpolator model mispredicts transformer OOD behaviour. — [arXiv:2310.16028](https://arxiv.org/abs/2310.16028)
- Huang, Yang, Bhattamishra, Sarrof, Krebs, Zhou, Nakkiran, Hahn (2024), arXiv:2410.02140. **[T]** This is a "rigorous theoretical framework" for causal transformers with learnable absolute positional encodings, characterizing functions "identifiable in the limit from sufficiently long inputs" under "an idealized inference scheme using a norm-based regularizer". Informal Thm 1 (from PDF): if f is expressible by a single *Limit Transformer* at all lengths (with restrictions on positional information), and $T_n$ reproduces f up to length n/2 while minimizing the regularizer, then for large n, $T_n$ matches f up to length n. C-RASP gives lower bounds (tasks provably length-generalize). Communication complexity gives upper bounds. The authors state they have "not proven this class is complete". **[E]** Experiments confirm success and failure predictions across algorithmic and formal-language tasks. The paper describes itself as formalizing the RASP-L conjecture. — [arXiv:2410.02140](https://arxiv.org/abs/2410.02140)
- Abbe, Bengio, Lotfi, Rizk (2023), arXiv:2301.13105, "Generalization on the Unseen (GOTU)". **[T+E]** For sparse Boolean functions and a class of models "including instances of Transformers, random features models, and linear networks", (S)GD learns "a min-degree-interpolator … on the unseen". This is an interpolator with minimal Fourier mass on high-degree basis elements. It explains length-generalization failures for Boolean tasks and motivates a *Degree-Curriculum*. This is an implicit-bias characterization, not a risk bound. — [arXiv:2301.13105](https://arxiv.org/abs/2301.13105)
- Ahuja & Mansouri (2024), arXiv:2402.04875. **[T]** They give "first provable guarantees on length and compositional generalization" for deep sets, transformers, SSMs, and RNNs trained to minimize prediction error. *Limited-capacity* versions achieve both forms of generalization "provided the training distribution is sufficiently diverse". There is a trade-off: more structural assumptions mean weaker diversity requirements. "Chain-of-thought supervision enables length generalization in higher capacity" models. Venue not re-verified. — [arXiv:2402.04875](https://arxiv.org/abs/2402.04875)
- Wiedemer, Mayilvahanan, Bethge, Brendel (2023), arXiv:2307.05596. **[T]** Compositionality is treated as a property of the data-generating process. They derive "mild conditions on only the support of the training distribution and the model architecture, which are sufficient for compositional generalization". Validated empirically. — [arXiv:2307.05596](https://arxiv.org/abs/2307.05596)
- Related provable context-length mismatch inside ICL: in Wu et al. 2023 (Thm 5.3, from PDF), the pretrained linear attention is Bayes-optimal only when inference context length M ≈ training length N. — [arXiv:2310.08391](https://arxiv.org/abs/2310.08391)

### Inferences
- **Proven vs. conjectured.** RASP-L is a conjecture with strong empirical support. Huang et al. turn a version of it into a theorem, but only for idealized regularized inference ("choose the minimum-norm transformer consistent with data up to length n/2") rather than SGD-trained models, and only asymptotically in n. No finite-sample length-generalization bound with explicit constants was found.
- Abbe et al.'s min-degree bias and Zhou et al.'s counterexample conflict on which inductive bias governs transformers' OOD behaviour. The report should present both as partial theories.
- A common thread links Q2 and Q3: intermediate supervision (CoT or scratchpads) helps length generalization in Zhou et al. (format engineering), Ahuja & Mansouri (CoT for higher-capacity models), and Joshi et al. (T-independence).

### Gaps
- I did not search for 2025–2026 length-generalization theory papers beyond what arXiv relevance search returned; that search (for "length generalization" AND "provable") returned only CoT papers. Newer formal length-generalization results may exist that I did not capture.
- Venues for Zhou et al. (believed ICLR 2024), Huang et al. (believed ICLR 2025), Abbe et al. (believed ICML 2023), and Wiedemer et al. (believed NeurIPS 2023) were not re-verified.

---

## Q4. Prompt-level PAC-Bayes and emergence/OOD theory; what is proven vs. stylized

### Takeaway
The most non-vacuous numerical generalization bounds anywhere in the LLM/foundation-model literature for this slice come from treating the **discrete prompt as the hypothesis** and an LLM's likelihood as the PAC-Bayes prior (Akinwande, Jiang, Sam, Kolter; ICLR 2024). Example: ImageNet with CLIP ViT-L/14 and handcrafted prompts gives a bound of 0.319 against a test error of 0.256. The bound is only valid if the frozen encoder never saw the prompt-engineering training set. The authors flag this as unverifiable for CLIP. 2025–2026 follow-ups extend this to low-data regimes with data-dependent priors and to adaptively selected ICL contexts. Emergence theory (Arora & Goyal) is a statistical framework built on *empirical* scaling laws, not a theorem about trained networks.

### Cited Findings

**Akinwande, Jiang, Sam, Kolter (2023), arXiv:2310.03957; ICLR 2024 [T + E]** — [arXiv:2310.03957](https://arxiv.org/abs/2310.03957); [ICLR 2024 proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/file/803b9c4a8e4784072fdd791c54d614e2-Paper-Conference.pdf); [mlanthology](https://mlanthology.org/iclr/2024/akinwande2024iclr-understanding/)
- **Bound (from PDF).** McAllester's PAC-Bayes bound (Thm 3.2):
  $$\mathbb E_Q R\le\mathbb E_Q r+\sqrt{\frac{D_{\rm KL}(Q\|P)+\log(n/\delta)+2}{2n-1}}.$$
  The posterior is a point mass on the found prompt $\hat\theta$ and the prior is an LLM's autoregressive probability over the K class prompts of length L. This gives the deterministic bound (eq. 9)
  $$R(\hat\theta)\le r(\hat\theta)+\sqrt{\frac{-\sum_{i=1}^K\sum_{j=1}^L\log p_{\rm LM}(\hat\theta^i_j\mid\hat\theta^i_{<j})+\log(n/\delta)+2}{2n-1}}.$$
  Derandomization is free because the space is discrete. The prior LM is LLaMA-7B and δ = 0.01.
- **Numbers (Table 2, from PDF; error = 0-1 error):**

  | Dataset | CLIP | Prompt | Train err | Test err | Uniform-convergence bound | PAC-Bayes bound |
  |---|---|---|---|---|---|---|
  | CIFAR-10 | B-16 | Greedy | 0.050 | 0.060 | 0.154 | 0.086 |
  | CIFAR-10 | L-14 | Greedy | 0.023 | 0.028 | 0.128 | 0.063 |
  | CIFAR-10 | L-14 | handcrafted | 0.040 | 0.040 | 0.145 | 0.078 |
  | CIFAR-100 | B-16 | Greedy | 0.208 | 0.255 | 0.537 | 0.317 |
  | CIFAR-100 | L-14 | Greedy | 0.142 | 0.180 | 0.471 | 0.266 |
  | CIFAR-100 | L-14 | handcrafted | 0.221 | 0.221 | 0.549 | 0.339 |
  | fMoW | L-14 | Greedy | 0.514 | 0.547 | 0.723 | 0.596 |
  | OfficeHome | L-14 | Greedy | 0.070 | 0.115 | 0.601 | 0.260 |
  | OfficeHome | L-14 | handcrafted | 0.926 | 0.928 | 1.457 | 1.119 (vacuous) |
  | ImageNet | L-14 | handcrafted | 0.243 | 0.256 | 0.448 | **0.319** |

- **Comparison with weight-space bounds (Table 1, from PDF).**
  - CIFAR-10: prompt PAC-Bayes 0.063, vs. Dziugaite et al. (2021) 0.230 (data-dependent prior) and Lotfi et al. (2022) 0.582 (0.166 with data-dependent prior).
  - CIFAR-100: 0.266, vs. Lotfi 0.946 / 0.444.
  - ImageNet: 0.319, vs. Zhou et al. (2019) 0.965 and Lotfi 0.930 / 0.409.
- **Key caveat (verbatim assumption).** The bound assumes "the image encoder is trained without access to the training set used for prompt engineering". This "could indeed be violated in practice" and is "difficult to verify for the e.g. CLIP encoder". The bound is also useful for model selection (SRM on the bound).
- The paper's text says "a generalization bound of 32% error for a full ImageNet classifier, which is within 6% of the actual test error". A related patent text says 31%. **Use the table value 0.319.** — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/803b9c4a8e4784072fdd791c54d614e2-Paper-Conference.pdf); [USPTO 12462552](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12462552)

**Follow-ups [T + E]**
- arXiv:2510.08413 (2025), "Prompts Generalize with Low Data: Non-vacuous Generalization Bounds for Optimizing Prompts with More Informative Priors". It notes that Akinwande et al.'s bounds "are non-vacuous only in data-rich scenarios". It proposes data-dependent PAC-Bayes priors based on "data-dependent prompt perplexity" to obtain non-vacuous bounds in low-data settings. I did not extract its numbers or full author list. — [arXiv:2510.08413](https://arxiv.org/html/2510.08413)
- Li & Long (2026), arXiv:2611.21251, prompt-*selection* certificates for adaptive ICL with $\sqrt{\kappa/k}$ rate (see Q1). These are non-vacuous on Banking77 with Qwen2.5-7B and GPT-4.1-mini. — [arXiv:2611.21251](https://arxiv.org/abs/2611.21251)
- Prompt Risk Control (Zollo et al., 2024) is cited by arXiv:2510.08413 as an alternative data-dependent (validation-calibrated) guarantee. It is a conformal/risk-control approach, not PAC-Bayes. — [arXiv:2510.08413](https://arxiv.org/pdf/2510.08413)

**Emergence and OOD theory**
- Arora & Goyal (2023), arXiv:2307.15936. **[T in a stylized statistical model; premises are empirical]** They analyse emergence "using the famous (and empirical) Scaling Laws of LLMs and a simple statistical framework". Contributions: (a) a link from cross-entropy loss to competence on basic skills; (b) a proof that scaling laws imply a strong inductive bias, which they call "slingshot generalization", that "appears to give competence levels at skills that violate usual generalization theory"; (c) competence on k-tuples of skills emerges at essentially the same scaling and rate as elementary skills. **Inferred:** this is conditional on assuming the scaling law and a random-bipartite skill-text graph. It is not a generalization bound on a trained network. — [arXiv:2307.15936](https://arxiv.org/abs/2307.15936)
- Kwon et al. (2025/2026) is the clearest *provable* ICL-OOD statement: a positive result within the span of training subspaces and a lower bound outside it (see Q1). — [arXiv:2505.14808](https://arxiv.org/abs/2505.14808)

### Inferences
- **Classification of the whole slice.**
  - **(a) Proven theorems:** Li et al. 2023; Bai et al. 2023; Zhang–Frei–Bartlett; Wu et al.; Wies et al.; Xie et al.; Kim–Nakamaki–Suzuki; Jin et al.; Kwon et al.; Guo et al. (RAG); Malach; Joshi et al.; Altabaa et al. 2025/2026; Hanneke et al.; Z. Li 2026; Yang–Srebro–Li; Balcan et al.; Kim & Suzuki; Wen et al.; Prystawski et al.; Bu et al.; Huang et al.; Abbe et al.; Ahuja & Mansouri; Wiedemer et al.; Arora & Goyal (conditional on empirical premises).
  - **(b) Empirically evaluated non-vacuous bound values:** Akinwande et al. (CLIP prompts, CIFAR/ImageNet/fMoW/OfficeHome); Li & Long 2026 (Banking77 ICL selection); reportedly arXiv:2510.08413 (low-data prompts; numbers not extracted).
  - **(c) Conjectures and empirical regularities:** RASP-L (Zhou et al.); task-diversity threshold (Raventós et al.); RLVR "support" findings (Yue et al.).
- Prompt-level bounds avoid "rethinking generalization" because the hypothesis class is tiny (hundreds of tokens under an LM prior) and the foundation model is treated as a fixed feature map. They say nothing about why the foundation model itself generalizes. That question is covered by other slices (compression and PAC-Bayes bounds for LLM pretraining).

### Open problems and critiques (this slice)
1. No ICL theorem covers softmax multi-layer transformers trained by SGD on natural-language pretraining. Existing bounds use linear attention, linear tasks, idealized ERM, or a parameter count that would be vacuous at scale.
2. CoT learnability is realizable and time-invariant. Noisy, agnostic, or partially correct CoT traces, and the e2e-vs-CoT gap for *learned* (not given) reasoning traces, remain open. Hanneke et al. show the e2e rate depends on the class in rich ways.
3. There is no generalization bound for RLVR or o1/R1-style outcome-reward RL on reasoning. Existing theory covers optimization or curriculum sample complexity only, and empirical work suggests RLVR mostly reweights base-model support.
4. Length generalization: there is no finite-sample theorem for SGD-trained transformers. Huang et al. is asymptotic, under idealized inference, and with absolute positional encodings.
5. Prompt PAC-Bayes validity depends on an unverifiable no-leakage assumption about the encoder's pretraining data. Bounds on OfficeHome with handcrafted prompts are vacuous (1.119).
6. Adaptive context selection (RAG, retrieval, prompt search) breaks i.i.d. assumptions. Li & Long 2026 is the first information-theoretic treatment that came up in this search. It is very recent and unreplicated.

### Gaps
- Numbers for arXiv:2510.08413 were not extracted, and its authors are not listed here.
- I could not verify whether Akinwande et al. report bounds for LLM text classification (beyond CLIP vision-language). The retrieved tables cover CLIP only.

### Reference list (all sections)
Venue is given only where a source retrieved in this session stated it.
- Abbe, Bengio, Lotfi, Rizk. Generalization on the Unseen, Logic Reasoning and Degree Curriculum. arXiv:2301.13105 (2023).
- Ahuja, Mansouri. On Provable Length and Compositional Generalization. arXiv:2402.04875 (2024).
- Akinwande, Jiang, Sam, Kolter. Understanding prompt engineering may not require rethinking generalization. arXiv:2310.03957; ICLR 2024.
- Akyürek, Schuurmans, Andreas, Ma, Zhou. What learning algorithm is in-context learning? arXiv:2211.15661 (2022).
- Altabaa, Montasser, Lafferty. CoT Information: Improved Sample Complexity under Chain-of-Thought Supervision. arXiv:2505.15927 (2025).
- Altabaa, Lafferty, Montasser. Optimal Autoregressive Chain-of-Thought Learning via Bagging. arXiv:2611.21597 (2026).
- Arora, Goyal. A Theory for Emergence of Complex Skills in Language Models. arXiv:2307.15936 (2023).
- Bai, Chen, Wang, Xiong, Mei. Transformers as Statisticians. arXiv:2306.04637 (2023).
- Balcan, Blum, Li, Sharma. On Learning Verifiers and Implications to Chain-of-Thought Reasoning. arXiv:2505.22650 (2025).
- Bu, Huang, Han, Nitanda, Wong, Zhang. Provable Benefit of Curriculum in Transformer Tree-Reasoning Post-Training. arXiv:2511.07372 (2025).
- Feng, Zhang, Gu, Ye, He, Wang. Towards Revealing the Mystery behind Chain of Thought. arXiv:2305.15408 (2023).
- Garg, Tsipras, Liang, Valiant. What Can Transformers Learn In-Context? arXiv:2208.01066 (2022).
- Guo, Tao, Ming, Nowak, Liang. RAG as Noisy In-Context Learning: A Unified Theory and Risk Bounds. arXiv:2506.03100 (2025).
- Hanneke, Mehalel, Moran. Sample Complexity of Autoregressive Reasoning: CoT vs. End-to-End. arXiv:2604.12013 (2026).
- Huang, Yang, Bhattamishra, Sarrof, et al. A Formal Framework for Understanding Length Generalization in Transformers. arXiv:2410.02140 (2024).
- Jin, Balasubramanian, Lai. ICL for Mixture of Linear Regressions. arXiv:2410.14183 (2024).
- Joshi, Vardi, Block, Goel, Li, Misiakiewicz, Srebro. A Theory of Learning with Autoregressive Chain of Thought. arXiv:2503.07932; COLT 2025.
- Kim, Nakamaki, Suzuki. Transformers are Minimax Optimal Nonparametric In-Context Learners. arXiv:2408.12186 (2024).
- Kim, Suzuki. Transformers Provably Solve Parity Efficiently with Chain of Thought. arXiv:2410.08633 (2024).
- Kwon, Xu, Yaras, Balzano, Qu. OOD Generalization of ICL: A Low-Dimensional Subspace Perspective. arXiv:2505.14808; AISTATS 2026 (PMLR 300:4285–4293).
- Li, Ildiz, Papailiopoulos, Oymak. Transformers as Algorithms: Generalization and Stability in In-context Learning. arXiv:2301.07067 (2023).
- Li, Liu, Zhou, Ma. Chain of Thought Empowers Transformers to Solve Inherently Serial Problems. arXiv:2402.12875 (2024).
- Li, Long. The Price of Choosing Examples: Context Overfitting in Adaptive In-Context Learning. arXiv:2611.21251 (2026).
- Li, Zhiyuan. The Optimal Sample Complexity of Learning Autoregressive Chain-of-Thought. arXiv:2607.07423 (2026).
- Malach. Auto-Regressive Next-Token Predictors are Universal Learners. arXiv:2309.06979 (2023).
- (Anonymous here) Prompts Generalize with Low Data: Non-vacuous Generalization Bounds for Optimizing Prompts with More Informative Priors. arXiv:2510.08413 (2025).
- Prystawski, Li, Goodman. Why think step by step? arXiv:2304.03843 (2023).
- Raventós, Paul, Chen, Ganguli. Pretraining task diversity and the emergence of non-Bayesian ICL for regression. arXiv:2306.15063 (2023).
- Wang, Dong, Lei. When does Chain-of-Thought Help: A Markovian Perspective. arXiv:2603.00306 (2026).
- Wen, Zhang, Lin, Zhang. From Sparse Dependence to Sparse Attention: How CoT Enhances Transformer Sample Efficiency. arXiv:2410.05459 (2024).
- Wen et al. RLVR Implicitly Incentivizes Correct Reasoning in Base LLMs. arXiv:2506.14245 (2025).
- Wiedemer, Mayilvahanan, Bethge, Brendel. Compositional Generalization from First Principles. arXiv:2307.05596 (2023).
- Wies, Levine, Shashua. The Learnability of In-Context Learning. arXiv:2303.07895 (2023).
- Wu, Zou, Chen, Braverman, Gu, Bartlett. How Many Pretraining Tasks Are Needed for ICL of Linear Regression? arXiv:2310.08391; ICLR 2024.
- Xie, Raghunathan, Liang, Ma. An Explanation of In-context Learning as Implicit Bayesian Inference. arXiv:2111.02080 (2021).
- Yang, Srebro, Li. Tight Sample Complexity of Transformers. arXiv:2606.09731 (2026).
- Yue et al. Does RL Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? arXiv:2504.13837 (2025).
- Zhang, Frei, Bartlett. Trained Transformers Learn Linear Models In-Context. arXiv:2306.09927 (2023).
- Zhou, Bradley, Littwin, Razin, et al. What Algorithms can Transformers Learn? A Study in Length Generalization. arXiv:2310.16028 (2023).
