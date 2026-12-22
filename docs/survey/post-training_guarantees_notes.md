# Post-training guarantees: generalization bounds and distribution-free guarantees for fine-tuning, alignment, evaluation and deployment of LLMs / foundation models

Scope note for the report writer. This slice covers (1) fine-tuning, transfer and multi-task bounds; (2) RLHF / preference learning / weak-to-strong theory; (3) domain-shift and adversarial-robustness bounds; (4) distribution-free (conformal / risk-control) guarantees on deployed LLM systems, including agents; (5) evaluation / benchmark statistics. Pretraining-scale compression bounds (e.g., Lotfi et al. 2023/2024) belong to another slice and are mentioned only where they feed post-training work.

Verification legend: **[T]** = proven theorem (form checked against the abstract or the PDF text retrieved this session); **[E]** = empirically evaluated bound or measured number; **[H]** = heuristic / empirical law / conjecture. **[mem]** = the exact inequality is quoted from standard knowledge of the paper, not re-read in the primary PDF this session; treat its constants as indicative. All arXiv IDs below were checked against arXiv / Semantic Scholar metadata during this session (titles and authors match). Papers dated 2026 are mostly preprints without peer review.

---

## Q1. Fine-tuning, transfer, meta- and multi-task learning bounds

### Takeaway
Fine-tuning bounds have moved from "distance from the pretrained initialization" PAC-Bayes bounds (2019–2022), which correlate with but do not certify generalization, to compression / PAC-Bayes certificates for parameter-efficient fine-tuning (PEFT) that are **numerically non-vacuous at the billion-parameter scale** (2024–2026: RLVR fine-tuning, LLM safety judges). Parallel theory for LoRA now gives matching upper and lower rates (≈ rd/n) in stylized regimes. Representation-learning theory (Tripuraneni–Jordan–Jin, Du et al.) explains *why* a pretrained representation reduces target-task sample complexity, but it relies on linear or well-specified models and on "task diversity" assumptions that cannot be checked for real pretraining.

### Cited Findings

**Distance-from-initialization / Hessian PAC-Bayes bounds (data-dependent prior = pretrained weights)**
- Nagarajan & Kolter (2019) argued empirically that distance from initialization is a key quantity for deep-net generalization; this is the conceptual basis for using the pretrained network as the PAC-Bayes prior mean. [H/E] — [arXiv:1901.01672](https://arxiv.org/abs/1901.01672)
- Li & Zhang (NeurIPS 2021) prove a PAC-Bayes bound for fine-tuning that "depends on the distance traveled in each layer during fine-tuning and the noise stability of the fine-tuned model"; they measure these quantities empirically and use the bound to motivate layer-wise distance constraints plus self-label-correction (gains of 1.76% on average over seven image tasks, 3.56% under label noise). The schematic form is gap ≲ Σ_layers (noise-stability factor × ‖W_i − Ŵ_i^{pre}‖_F)/√n [T, form schematic]. — [arXiv:2111.04578](https://arxiv.org/abs/2111.04578)
- Ju, Li & Zhang (ICML 2022) replace the Frobenius distance by a Hessian-weighted distance. From the paper's Table/Figure 1: basic fine-tuning gap ≲ $\sum_{i=1}^{L}\sqrt{v_i^\top H_i^{+} v_i}\,/\sqrt{n}$, versus a distance-regularized version $\sum_{i=1}^{L}\sqrt{\mathrm{Tr}[H_i^{+}]\,\|v_i\|^2}\,/\sqrt{n}$, where $v_i$ is the layer-$i$ displacement from the pretrained weights and $H_i^{+}$ the positive part of the loss Hessian (max over training points). The paper states the Hessian measure "can match the scale of the observed generalization gap", whereas the Frobenius-distance measure is ~$10^{74}$-scale in their Figure 1 plot (i.e. vacuous by many orders of magnitude). [T + E: matches *scale* of gap on image classification; not a certified bound on LLMs] — [arXiv:2206.02659](https://arxiv.org/abs/2206.02659)
- Dziugaite et al. (2021) show that using part of the data to choose the prior (data-dependent priors) is often necessary for tight PAC-Bayes bounds; pretrained-weight priors in fine-tuning are a special case of this idea. [T/E] — [arXiv:2006.10929](https://arxiv.org/abs/2006.10929)

**Kernel / intrinsic-dimension views of LM fine-tuning**
- Malladi et al. (ICML 2023) extend the NTK to Adam and, via Tensor Programs, characterize when fine-tuning of pretrained LMs is kernel-like; on 14 NLP tasks, prompt-based (masked-word) fine-tuning "often induces kernel-based dynamics". This explains why fine-tuning 10^8+ parameters on dozens of examples need not overfit (kernel regime → norm-based kernel generalization), but it is an explanatory model, not a computed bound. [T (dynamics) + E] — [arXiv:2210.05643](https://arxiv.org/abs/2210.05643)
- Aghajanyan, Zettlemoyer & Gupta (ACL 2021): optimizing only 200 random-projected parameters gets RoBERTa to 90% of full fine-tuning performance on MRPC; larger pretrained models have lower intrinsic dimension; they derive intrinsic-dimension-based compression bounds "independent of the full parameter count". [E + T (Occam-style)] — [arXiv:2012.13255](https://arxiv.org/abs/2012.13255)
- Lotfi et al. (NeurIPS 2022) PAC-Bayes compression bounds (prior = compressed description, data-dependent through pretrained/transfer initialization) gave non-vacuous bounds including in transfer-learning settings. [T + E] — [arXiv:2211.13609](https://arxiv.org/abs/2211.13609)
- Kumar et al. (ICLR 2022) prove, in a two-layer linear setting, that full fine-tuning can distort pretrained features and underperform linear probing out-of-distribution; this is a *negative* generalization result for fine-tuning under shift. [T] — [arXiv:2202.10054](https://arxiv.org/abs/2202.10054)
- Shachaf, Brutzkus & Globerson (NeurIPS 2021) analyze fine-tuning with linear teachers, showing that the generalization of fine-tuning depends on the alignment between the source and target teachers relative to the data covariance. [T] — [arXiv:2107.01641](https://arxiv.org/abs/2107.01641)

**LoRA / PEFT bounds (2025–2026)**
- Kratsios, Cheng, Lucchi & Sáez de Ocáriz Borde (2025, preprint): for asymmetric LoRA with frozen random factors, the generalization gap of a *single* run concentrates, with high-probability rate $\tilde O(\sqrt{r}/\sqrt{N})$ for rank $r$ and $N$ samples, and a matching lower bound $\Omega(1/\sqrt{N})$ (in $N$). [T] — [arXiv:2506.14530](https://arxiv.org/abs/2506.14530)
- Arunan (2026, single-author preprint): local-Rademacher upper bound $\tilde O(rd/n)$ on excess risk of rank-$r$ LoRA ERM when the target adaptation has rank ≤ r, and a matching minimax lower bound $\Omega(rd/n)$ via Fano packing; over-ranking hurts constrained ERM but is harmless for nuclear-norm-then-truncate estimators. Validated on DistilBERT/RoBERTa on SST-2 / MRPC (U-shaped validation loss, permutation p = 0.016). Regime: "well-specified locally quadratic". [T + E; unreviewed] — [arXiv:2607.27680](https://arxiv.org/abs/2607.27680)

**Non-vacuous certificates for post-trained LLMs (2025–2026) — the most practically relevant numbers in this slice**
- Zhu, Alur & Kang (Jul 2026, preprint), "Non-vacuous generalization bounds for RLVR": Theorem 1 (PAC-Bayes/Occam compression bound for RL with verifiable rewards, using Gumbel-max reparameterization so that generation noise $\xi$ is hypothesis-independent): with prob. ≥ 1−δ, for all h,
  $$R(h)\;\ge\;\frac{1}{mn}\sum_{i=1}^{m}\sum_{j=1}^{n} r\big(x_i,g(x_i,\xi_{ij};h)\big)\;-\;\Delta\Big(\sqrt{\tfrac{1}{n}}+1\Big)\sqrt{\frac{C(h)\log 2+2\log C(h)+\log(2/\delta)}{2m}},$$
  where $m$ = training prompts, $n$ = samples per prompt, $C(h)$ = compressed size in bits, $\Delta$ = reward range. Their "Progressive RLVR" (RLVR + on-policy distillation + TinyLoRA + quantization) keeps 84–97% of standard LoRA performance while being 14,796× more compressible; bounds are non-vacuous in math, programming, general-knowledge reasoning and Text-to-SQL, "exceed the accuracy of the base model by 9–51%" and lie "within 6–11%" of the fine-tuned models' accuracy; billion-parameter scale. Extensions to multi-turn RLVR and OOD evaluation. [T + E] — [arXiv:2607.14506](https://arxiv.org/abs/2607.14506)
- Lamb, Torr & Rudner (Nov 2026, preprint), "Tight PAC-Bayes generalisation guarantees for LLM judges": certify the risk of safety-judge (guardrail) models fine-tuned with PEFT, for 0–1 and Brier risk, **without a held-out validation set**, using a generalized Catoni-style PAC-Bayes bound, Elias-δ coding and Brotli compression. Their LoRA-GT (one shared quantization scale across layers; e.g., 576 → 80 bits of description) gives the tightest certificates in all 40 model–dataset–loss cases across five guardrail models and four benchmarks. Example: on BeaverTails, the certificate falls from 1.000 (vacuous, standard LoRA) to 0.169–0.226 for quantized LoRA-GT, at a cost of 2.1–6.7 points higher 0–1 test risk. Finding: tightness is "governed more by adaptation complexity than by base model scale". [T + E] — [arXiv:2611.20818](https://arxiv.org/abs/2611.20818)
- Labiad et al. (2025, preprint) "Tuning without peeking": BBoxER, a black-box evolutionary post-training method whose limited information flow from data yields non-vacuous generalization bounds plus guarantees against poisoning / extraction; LLM reasoning benchmarks. Exact bound values not extracted this session. [T + E] — [arXiv:2507.01752](https://arxiv.org/abs/2507.01752)
- Context: Lotfi et al. (ICML 2024) first non-vacuous bounds for pretrained LLMs via SubLoRA and prediction smoothing for unbounded log-likelihood; the 2026 post-training certificates above build directly on this machinery. — [arXiv:2312.17173](https://arxiv.org/abs/2312.17173)

**Transfer / meta / multi-task / representation learning**
- Pentina & Lampert (ICML 2014): PAC-Bayes bound for lifelong learning with a hyper-prior over priors; bound on expected transfer risk = average empirical risk + task-level KL(Q‖P)/√n terms + environment-level KL(𝒬‖𝒫)/√T term, unifying parameter- and representation-transfer. [T, form mem] — [arXiv:1311.2838](https://arxiv.org/abs/1311.2838)
- Maurer, Pontil & Romera-Paredes (JMLR 2016): multitask representation-learning bounds of the form excess risk ≲ $\frac{L\,G(\mathcal H(\bar X))}{nT} + \frac{Q\,\sup_h\|h(\bar X)\|}{n\sqrt{T}}$ + confidence term (Gaussian-complexity based), identifying regimes (sample size, number of tasks, intrinsic dimension) where shared representations beat independent learning. [T, form mem] — [arXiv:1505.06279](https://arxiv.org/abs/1505.06279)
- Tripuraneni, Jordan & Jin (NeurIPS 2020): for tasks $f_j\circ h$, with task diversity ν, learning the shared representation from $t$ tasks needs sample complexity scaling as $C(\mathcal H)+tC(\mathcal F)$, and a new task then needs only $C(\mathcal F)$; schematically, transfer excess risk ≲ $\frac{1}{\nu}\Big(\sqrt{\frac{C(\mathcal H)+tC(\mathcal F)}{nt}}\Big)+\sqrt{\frac{C(\mathcal F)}{m}}$ (Gaussian-complexity chain rule). [T] — [arXiv:2006.11650](https://arxiv.org/abs/2006.11650)
- Du, Hu, Kakade, Lee & Lei (ICLR 2021): with a low-dimensional common representation, target excess risk $O\big(\frac{\mathcal C(\Phi)}{n_1T}+\frac{k}{n_2}\big)$; linear case $O\big(\frac{dk}{n_1T}+\frac{k}{n_2}\big)$ vs. $O(d/n_2)$ without transfer. [T] — [arXiv:2002.09434](https://arxiv.org/abs/2002.09434)

### Inferences
- The "distance-from-pretrained-weights" bounds are best viewed as generalization *measures* (correlational diagnostics); the only post-training results in this slice that produce certified non-vacuous numbers on billion-parameter LLMs are compression/PAC-Bayes certificates that require *deliberately* compressing the adapter (TinyLoRA, quantization, shared scales), i.e. certificates apply to a modified, slightly worse model (84–97% performance retention; 2.1–6.7 points higher risk).
- Pretraining enters these certificates only through the prior (the base model is "free", because it is independent of the fine-tuning sample). Consequently they certify generalization over the **fine-tuning distribution**, not robustness to distribution shift or to the broader capabilities that pretraining confers.
- LoRA rate results ($\sqrt{r/N}$, $rd/n$) give the right qualitative scaling (adapter rank × width), but real LoRA has $rd$ in the millions, so these rates alone would be vacuous at LLM scale without compression arguments.

### Gaps
- Could not retrieve exact numeric bound values for Labiad et al. (BBoxER) or per-task bound tables for Zhu–Alur–Kang (only the abstract-level ranges).
- No primary-source verification this session of the exact constants in Pentina–Lampert and Maurer et al. (forms given are standard-knowledge [mem]).
- Did not find a peer-reviewed, non-vacuous bound for *full-parameter* supervised fine-tuning of a modern LLM; all non-vacuous results are PEFT + compression.
- Searched for "LoRA generalization bound" broadly; may have missed information-theoretic (mutual-information) bounds for PEFT published 2024–2026.

---

## Q2. RLHF / preference learning / reward models / weak-to-strong generalization

### Takeaway
The theory of preference-based alignment is now a mature offline/online RL-style sample-complexity theory for the **KL-regularized contextual bandit** model of RLHF: MLE reward estimation under Bradley–Terry–Luce with pessimism needs coverage assumptions; KL regularization gives fast $O(1/\epsilon)$ rates; offline DPO requires global coverage whereas online methods need only partial coverage; $\chi^2$-regularization gives provable robustness to over-optimization. These are guarantees on **policy suboptimality under a well-specified (often linear) reward model**, not numeric bounds on real LLMs. Reward over-optimization itself remains documented by empirical scaling laws. Weak-to-strong (W2S) theory explains the phenomenon via misfit/expansion arguments in stylized models.

### Cited Findings

**Reward-model estimation and offline RLHF**
- Zhu, Jordan & Jiao (ICML 2023): with linear reward $r_\theta=\theta^\top\phi$, the MLE under BTL and Plackett–Luce converges; but greedy policy on the MLE can fail while **pessimistic MLE** succeeds under coverage. [T] Form [mem]: $\|\hat\theta-\theta^\star\|_{\Sigma_{\mathcal D}+\lambda I}\le C\sqrt{\frac{d+\log(1/\delta)}{\gamma^2 n}+\lambda B^2}$ and suboptimality $\le C\,\big\|(\Sigma_{\mathcal D}+\lambda I)^{-1/2}\mathbb E_{s}[\phi(s,\pi^\star(s))]\big\|_2\sqrt{\frac{d+\log(1/\delta)}{\gamma^2 n}+\lambda B^2}$, with $\gamma$ depending on reward range (link curvature). The norm term is a coverage (concentrability) coefficient. Also first sample-complexity bound for max-entropy IRL. — [arXiv:2301.11270](https://arxiv.org/abs/2301.11270)
- Sun, Shen & Ton (2024): convergence rate for Bradley–Terry reward models built on deep-network embeddings, and argue only *order consistency* is needed; >12,000 experimental setups, 6 base LLMs. [T + E] — [arXiv:2411.04991](https://arxiv.org/abs/2411.04991)

**KL-regularized RLHF: sample complexity**
- Xiong et al. (ICML 2024): first finite-sample guarantees for the reverse-KL-regularized contextual-bandit formulation of RLHF in offline, online and hybrid settings; motivates iterative (online) DPO and multi-step rejection sampling, which outperform DPO / RSO empirically. [T + E] — [arXiv:2312.11456](https://arxiv.org/abs/2312.11456)
- Zhao, Ye, Gu & Zhang (NeurIPS 2024): sharp analysis shows KL-regularized contextual bandits/RLHF enjoy $O(1/\epsilon)$ sample complexity for small $\epsilon$ (vs. $O(1/\epsilon^2)$ previously), and with sufficient reference-policy coverage a two-stage mixed sampling strategy has only *additive* dependence on the coverage coefficient. [T] — [arXiv:2411.04625](https://arxiv.org/abs/2411.04625)
- Liu (Nov 2026, single-author preprint): for a discounted MDP with $K$ state–action pairs, the plug-in estimator is $\epsilon$-optimal with $\tilde O\big(\frac{KH^3}{\epsilon\max\{\epsilon,\beta\}}+KH\big)$ samples and a matching lower bound for $\epsilon\lesssim\min\{H,H^2/\beta\}$ (β = KL temperature). [T; unreviewed] — [arXiv:2611.13480](https://arxiv.org/abs/2611.13480)
- Xie et al. (2024, XPO): adding an exploration bonus to online DPO gives provable sample-efficient convergence "irrespective of whether the initial model has good coverage", using the view that DPO implicitly performs $Q^\star$-approximation in a KL-regularized MDP. [T + preliminary E] — [arXiv:2405.21046](https://arxiv.org/abs/2405.21046)

**Offline vs. online, DPO generalization, overoptimization**
- Song et al. (NeurIPS 2024): a **global** coverage condition is necessary and sufficient for offline contrastive methods (DPO) to converge to the optimal policy, while **partial** coverage suffices for online RL; proposes HyPO. [T + E] — [arXiv:2406.01462](https://arxiv.org/abs/2406.01462)
- Shi, Song, Zhou, Zhang, Fazel & Du (2025): decomposes the RLHF-vs-DPO gap into explicit (misspecification) and implicit (finite-sample) representation gaps; constructs a sparse-reward example where two-stage RLHF needs significantly fewer samples than DPO. [T] — [arXiv:2505.19770](https://arxiv.org/abs/2505.19770)
- Im & Li (NeurIPS 2024): generalization bound for DPO after a *finite number of gradient steps*, via reward-margin trajectories, showing that generalization error grows with the diversity of values/concepts to be learned (a "theoretical scaling law" in number of clusters vs. samples). [T + E on contemporary LLMs] — [arXiv:2408.03459](https://arxiv.org/abs/2408.03459)
- Huang et al. (2024, χPO): KL-regularization "is too weak to prevent overfitting" in offline alignment; replacing DPO's log link with a χ²-based link implements pessimism and achieves sample complexity with **single-policy concentrability**, "provably robust to overoptimization". [T] — [arXiv:2407.13399](https://arxiv.org/abs/2407.13399)
- Chidambaram, Seetharaman & Syrgkanis (2024): with heterogeneous annotators, binary comparisons cannot identify latent preferences even with infinite users, while rankings over ≥3 responses ensure identifiability. [T] — [arXiv:2405.15065](https://arxiv.org/abs/2405.15065)
- Gao, Schulman & Hilton (ICML 2023): reward over-optimization measured with a gold reward model; gold score vs. KL distance follows different functional forms for RL and best-of-n, with coefficients scaling smoothly with reward-model size. **This is an empirical scaling law [H/E], not a bound.** — [arXiv:2210.10760](https://arxiv.org/abs/2210.10760)

**Weak-to-strong generalization theory**
- Burns et al. (ICML 2024): empirical phenomenon—GPT-4-class students fine-tuned on GPT-2-level labels recover part of the gap (performance-gap-recovered metric). [E] — [arXiv:2312.09390](https://arxiv.org/abs/2312.09390)
- Charikar, Pabbaraju & Shiragur (NeurIPS 2024): regression with squared loss, strong-model function class $\mathcal F_s$ convex and realizable: **gain ≥ misfit**, i.e. [T, form checked]
  $$\mathbb E\big(f_{sw}\circ h_s-f^\star\circ h^\star\big)^2\;\le\;\mathbb E\big(f_w\circ h_w-f^\star\circ h^\star\big)^2-\mathbb E\big(f_{sw}\circ h_s-f_w\circ h_w\big)^2,$$
  with finite-sample versions; misfit can be used to predict the gain and select weak models. — [arXiv:2405.15116](https://arxiv.org/abs/2405.15116)
- Yao et al. (2025) extend the misfit result to KL-divergence losses for classification and give upper and lower bounds on generalization and calibration error of the strong model; Xu et al. (2025) generalize via Bregman bias–variance decomposition without requiring convexity of the student class; Yao et al. (2025) analyze f-divergence losses. [T] — [arXiv:2502.01458](https://arxiv.org/abs/2502.01458); [arXiv:2505.24313](https://arxiv.org/abs/2505.24313); [arXiv:2506.03109](https://arxiv.org/abs/2506.03109)
- Lang, Sontag & Vijayaraghavan (NeurIPS 2024): bounds based on **expansion** of the data distribution / student class capture "pseudolabel correction" and "coverage expansion"; expansion can be checked from finite data. [T + E] — [arXiv:2405.16043](https://arxiv.org/abs/2405.16043)
- Somerstep et al. (ICLR 2025): W2S as transfer of a latent concept prior; naive fine-tuning has fundamental limitations, a refinement approach provably overcomes them. [T + E] — [arXiv:2405.16236](https://arxiv.org/abs/2405.16236)
- Wu & Sahai (ICLR 2025): spiked-covariance overparameterized model, two asymptotic phases (successful generalization vs. random guessing) via benign overfitting. Ildiz et al. (ICLR 2025): ridgeless high-dimensional distillation—W2S can beat strong-label training at the same data budget but **cannot improve the data scaling law**. Medvedev et al. (ICML 2025): W2S occurs even in random-feature networks, enabled by early stopping, with quantitative limits. Xue, Li & Mirzasoleiman (ICML 2025): representation-kernel characterization predicting W2S trends across 52 LLMs on 5 NLP tasks. Shin, Cooper & Sala (ICLR 2025): "overlap density" mechanism. [T + E] — [arXiv:2410.04638](https://arxiv.org/abs/2410.04638); [arXiv:2410.18837](https://arxiv.org/abs/2410.18837); [arXiv:2503.02877](https://arxiv.org/abs/2503.02877); [arXiv:2502.00620](https://arxiv.org/abs/2502.00620); [arXiv:2412.03881](https://arxiv.org/abs/2412.03881)

### Inferences
- Every RLHF guarantee above is a **policy-suboptimality** bound in a contextual-bandit / MDP abstraction with realizable reward class and a concentrability coefficient; none is evaluated numerically on a production LLM, and concentrability for natural-language policies is not estimable in practice. The RLVR compression certificate (Zhu–Alur–Kang 2026, Q1) is the only *numerical* post-training generalization certificate for RL-trained LLMs I found.
- A consistent theme: the KL penalty is both what makes fast rates possible (Zhao et al.) and insufficient to prevent over-optimization offline (Huang et al.); stronger divergences (χ²) or online data are the theory's prescriptions.
- W2S theory is stylized (convex regression, random features, Gaussian covariates). The Ildiz et al. "no scaling-law improvement" result and Charikar et al.'s misfit identity jointly suggest W2S gains are bounded by what the student's representation already encodes.

### Gaps
- Exact constants for Zhu–Jordan–Jiao were stated from memory (form [mem]).
- Found no theorem connecting reward-model generalization error to the *empirical* Gao et al. over-optimization curves; the overoptimization literature 2024–2026 (e.g., reward-model ensembles, WARM) is mostly empirical.
- No 2025–2026 non-vacuous bound for DPO/RLHF on real preference data (as opposed to RLVR) was found.

---

## Q3. Domain adaptation / distribution-shift and adversarial-robustness bounds

### Takeaway
The classical shift bounds (Ben-David et al. H∆H-divergence; Mansour–Mohri–Rostamizadeh discrepancy) remain the reference forms; they are rarely computable for LLMs because the divergence term is defined over the hypothesis class and the joint-optimal error λ is unobservable. In practice, LLM post-training work handles shift either by (a) deploying distribution-free methods with explicit shift corrections (weighted conformal, adaptive/online conformal, DS-CP; see Q4), or (b) certifying only in-distribution risk (Q1). Adversarial-robustness bounds show an unavoidable dimension dependence of adversarial Rademacher complexity; randomized smoothing gives per-input certificates.

### Cited Findings
- Ben-David, Blitzer, Crammer, Kulesza, Pereira & Vaughan (Mach. Learn. 2010): for all $h\in\mathcal H$, $\epsilon_T(h)\le\epsilon_S(h)+\tfrac12 d_{\mathcal H\Delta\mathcal H}(\mathcal D_S,\mathcal D_T)+\lambda$, with $\lambda=\min_{h}\,[\epsilon_S(h)+\epsilon_T(h)]$, plus a finite-sample version with VC terms. [T, form mem] — [DOI:10.1007/s10994-009-5152-4](https://doi.org/10.1007/s10994-009-5152-4)
- Mansour, Mohri & Rostamizadeh (COLT 2009) introduce the **discrepancy distance** for arbitrary losses, give Rademacher bounds for estimating it from finite samples, and adaptation bounds for regularized algorithms (SVM, KRR). Form [mem]: $\mathcal L_T(h)\le\mathcal L_T(h_T^\star)+\mathcal L_S(h,h_S^\star)+\mathrm{disc}(\mathcal D_S,\mathcal D_T)+\mathcal L_S(h_S^\star,h_T^\star)$. [T] — [arXiv:0902.3430](https://arxiv.org/abs/0902.3430)
- Kumar et al. (ICLR 2022) give a provable case where full fine-tuning underperforms linear probing OOD (feature distortion). [T] — [arXiv:2202.10054](https://arxiv.org/abs/2202.10054)
- Zhu–Alur–Kang (2026) extend their RLVR certificate to OOD evaluation (details not extracted). — [arXiv:2607.14506](https://arxiv.org/abs/2607.14506)
- Yin, Ramchandran & Bartlett (ICML 2019): for ℓ∞ attacks, adversarial Rademacher complexity of linear classifiers is never smaller than the natural one and has an **unavoidable dimension dependence unless the weight vector has bounded ℓ1 norm**; dimension dependence persists for neural nets; margin bounds for one-hidden-layer ReLU with a surrogate loss. [T] — [arXiv:1810.11914](https://arxiv.org/abs/1810.11914)
- Cohen, Rosenfeld & Kolter (ICML 2019): randomized smoothing gives a certified ℓ2 radius $R=\frac{\sigma}{2}\big(\Phi^{-1}(\underline{p_A})-\Phi^{-1}(\overline{p_B})\big)$ for the smoothed classifier, with Monte-Carlo confidence. [T, form mem] — [arXiv:1902.02918](https://arxiv.org/abs/1902.02918)

### Inferences
- For LLM deployment, "shift bounds" are effectively replaced by **calibration-time** guarantees that are re-established on data from the deployment distribution (conformal/risk control) or by **online/anytime** procedures that do not require exchangeability (Gibbs–Candès ACI; e-process methods), see Q4.
- No result found gives a computable, non-vacuous H∆H/discrepancy bound for a fine-tuned LLM on a natural shift.

### Gaps
- Did not retrieve 2024–2026 papers providing shift bounds specific to foundation models with numeric evaluation; OpenAlex search ("distribution shift generalization bound foundation models") returned mostly empirical OOD papers.
- Certified robustness for LLM token-level attacks (e.g., smoothing over edits / prompt-injection certification) not covered in depth in this slice.

---

## Q4. Distribution-free guarantees used in practice for LLMs and agents (conformal prediction, risk control)

### Takeaway
Conformal prediction and its generalizations (Conformal Risk Control, Learn-Then-Test) are currently the **only widely deployed finite-sample guarantees on the behavior of a deployed LLM system**. They are model-agnostic (treat the LLM as a black box score generator), hold for any model size, and are non-vacuous by construction, but they are **marginal** guarantees over a calibration+test draw that requires **exchangeability** between calibration data and deployment queries, and they certify a calibrated *wrapper* (set, filter, abstention or threshold), not the LLM itself. 2025–2026 work extends them to tail risks, LLM judges, agent tool calls, and non-exchangeable online streams (anytime-valid e-processes).

### Cited Findings

**Core guarantees**
- Split conformal (Angelopoulos & Bates tutorial): for exchangeable $(X_i,Y_i)_{i=1}^{n+1}$, $\mathbb P(Y_{n+1}\in C(X_{n+1}))\ge 1-\alpha$, and with continuous scores also $\le 1-\alpha+\frac{1}{n+1}$; **marginal** over calibration and test. [T] — [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
- Conformal Risk Control (Angelopoulos, Bates, Fisch, Lei, Schuster; ICLR 2024): controls $\mathbb E[L_{n+1}(\hat\lambda)]\le\alpha$ for any monotone bounded loss, choosing $\hat\lambda=\inf\{\lambda:\frac{n}{n+1}\hat R_n(\lambda)+\frac{B}{n+1}\le\alpha\}$ [form mem]; tight up to $O(1/n)$; extensions to distribution shift, quantile risk, U-statistics; NLP example with token-level F1. [T] — [arXiv:2208.02814](https://arxiv.org/abs/2208.02814)
- Learn-Then-Test (Angelopoulos, Bates, Candès, Jordan, Lei; Ann. Appl. Stat.): reframes risk control as multiple hypothesis testing ($H_\lambda: R(\lambda)>\alpha$), giving $\mathbb P\big(\sup_{\lambda\in\hat\Lambda}R(\lambda)\le\alpha\big)\ge1-\delta$ for **non-monotone** risks via FWER control (Bonferroni, fixed-sequence) on finite-sample p-values (e.g., Hoeffding–Bentkus). [T] — [arXiv:2110.01052](https://arxiv.org/abs/2110.01052)
- Barber, Candès, Ramdas & Tibshirani (Ann. Stat. 2023): coverage under non-exchangeability degrades by at most a weighted total-variation term, $\ge 1-\alpha-\sum_i\tilde w_i\,d_{TV}(Z,Z^{(i)})$ [form mem]. Gibbs & Candès (NeurIPS 2021): adaptive conformal inference gives long-run average coverage under arbitrary shift. Gibbs, Cherian & Candès (JRSS-B 2025): conditional coverage over a function class. [T] — [arXiv:2202.13415](https://arxiv.org/abs/2202.13415); [arXiv:2106.00170](https://arxiv.org/abs/2106.00170); [arXiv:2305.12616](https://arxiv.org/abs/2305.12616)

**LLM-specific applications**
- Kumar et al. (2023): conformal prediction sets for LLM multiple-choice QA; uncertainty correlates with accuracy; explicitly studies the exchangeability assumption for out-of-subject questions. [E] — [arXiv:2305.18404](https://arxiv.org/abs/2305.18404)
- Quach et al. (ICLR 2024), Conformal Language Modeling: calibrate a sampling stopping rule and rejection rule (via LTT) so the returned set "contains at least one acceptable answer with high probability", and identify independently correct sub-components; open-domain QA, summarization, radiology reports. Guarantee form: $\mathbb P\big(\mathbb P(\exists y\in\mathcal C_{\lambda}(X): A(X,y)=1)\ge 1-\epsilon\big)\ge 1-\delta$. [T + E] — [arXiv:2306.10193](https://arxiv.org/abs/2306.10193)
- Mohri & Hashimoto (ICML 2024), Conformal Factuality: for exchangeable $(X_i,Y_i^\star)$, the back-off LM $\bar L$ satisfies $\mathbb P\big(Y^\star_{n+1}\in E(\bar L(X_{n+1}))\big)\ge1-\alpha$ (output entailed by reference knowledge); "80–90% correctness guarantees while retaining the majority of the LM's original output" on FActScore, NaturalQuestions, MATH. [T + E] — [arXiv:2402.10978](https://arxiv.org/abs/2402.10978)
- Cherian, Gibbs & Candès (NeurIPS 2024): conditional-conformal claim filtering that adaptively issues weaker guarantees to preserve utility, plus differentiating through the conformal procedure to improve the scoring function; biographies and medical QA. [T + E] — [arXiv:2406.09714](https://arxiv.org/abs/2406.09714)
- Zollo et al. (ICLR 2024), Prompt Risk Control: select prompts using rigorous upper bounds on risk measures including worst-case / tail (quantile-based) and disparity measures, with shift extensions; chat, medical summarization, code. [T + E] — [arXiv:2311.13628](https://arxiv.org/abs/2311.13628)
- Chen, Shen, Deng & Lei (ICML 2025), Conformal Tail Risk Control: high-confidence control of any **distortion risk measure** (weighted average of loss quantiles) for black-box LLMs via conformal risk control + L-statistics; targets toxic/offensive tail events and human–machine scorer misalignment. [T + E] — [arXiv:2502.20285](https://arxiv.org/abs/2502.20285)
- Rubashevskii et al. (2026): prompt-adaptive conformal factuality improving conditional coverage while retaining marginal guarantees; Lin et al. (2025) DS-CP reweights calibration points by proximity to the test prompt for domain shift (MMLU). [T + E] — [arXiv:2604.13991](https://arxiv.org/abs/2604.13991); [arXiv:2510.05566](https://arxiv.org/abs/2510.05566)

**Agents / planners / tool calls / judges**
- Ren et al. (CoRL 2023), KnowNo: conformal prediction over LLM-planner options gives statistical guarantees on task completion while minimizing human help in multi-step robot planning. [T + E] — [arXiv:2307.01928](https://arxiv.org/abs/2307.01928)
- Rahman et al. (2026, preprint): role-stratified per-field conformal risk control for LLM **tool calls**; aggregate certification lets a rare high-risk argument role be "averaged away", whereas per-role calibration gives finite-sample per-role guarantees "under exchangeability or after recalibration"; AgentDojo and InjecAgent with six LMs. [T + E] — [arXiv:2607.24343](https://arxiv.org/abs/2607.24343)
- Khosravi & Huo (2026, preprint), Conformal Selective Acting: for adaptively updated RLVR-trained LLMs on non-exchangeable streams, a per-threshold Ville-type e-process on a Bonferroni grid yields an **anytime-pathwise selective-risk bound** $R_T^{\mathrm{act}}\le\alpha+O(N_T^{-1/2})$; 480 + 160 streams and 10,300 live online-LoRA rounds. Notes that offline conformal-risk methods need exchangeability and online-conformal methods bound only long-run averages. [T + E; unreviewed] — [arXiv:2605.20270](https://arxiv.org/abs/2605.20270)
- Badshah, Emami & Sajjad (2026), SCOPE: selective conformal pairwise LLM judging, error among non-abstained judgments ≤ α under exchangeability; empirical FDR ≈ 0.097–0.099 at α = 0.10, up to 2.4× more accepted judgments. [T + E] — [arXiv:2602.13110](https://arxiv.org/abs/2602.13110)
- Pang et al. (2025): bootstrapped/randomized batched CRC as an API-level ship/abstain/escalate actuator. [T + E] — [arXiv:2509.23007](https://arxiv.org/abs/2509.23007)

### Inferences
- What is guaranteed is a property of the **deployed wrapper on the calibration distribution**: e.g., "with probability ≥ 1−α over a fresh exchangeable query and the calibration set, the filtered output is entailed by the reference" — not that the LLM generalizes. The guarantee is only as good as (i) exchangeability between calibration prompts and production prompts and (ii) the correctness of the labels/judgments used in calibration (often human or LLM-annotated entailment).
- Exchangeability breaks for agents (adaptive, sequential, user-influenced inputs; online-updated policies). The 2025–2026 frontier is anytime-valid / e-process and role-stratified methods, which give pathwise or per-component guarantees at the cost of conservativeness.
- Marginal guarantees can hide poor conditional validity on subgroups/topics; conditional-conformal (Gibbs et al.; Cherian et al.) trades guarantee strength for utility.

### Gaps
- Did not verify the exact LTT p-value construction or CRC threshold constants against the PDFs (forms [mem]).
- No systematic numbers on how often exchangeability fails in real LLM deployments; Kumar et al. 2023 study it only for out-of-subject MCQ.
- 2025–2026 agentic conformal papers retrieved here are mostly unreviewed preprints.

---

## Q5. Evaluation / benchmark generalization, adaptive data analysis, contamination, statistics of LLM evals

### Takeaway
Benchmark scores are estimates of a population risk subject to (i) sampling noise—often under-reported and, for small benchmarks, mis-estimated by CLT intervals; (ii) adaptive overfitting from test-set reuse, which theory (adaptive data analysis) says can be severe but which replication studies find small in practice; and (iii) contamination, which can be tested for with exchangeability-based permutation tests. Prediction-powered inference (PPI) and related estimators give valid confidence intervals when cheap LLM-judge labels are combined with a small set of human labels.

### Cited Findings

**Adaptive data analysis / test-set reuse**
- Dwork, Feldman, Hardt, Pitassi, Reingold & Roth (STOC 2015; NeurIPS 2015; Science 2015): differential-privacy-based mechanisms (e.g., Thresholdout / reusable holdout) allow many adaptively chosen queries on a holdout set while preserving statistical validity, versus naive reuse whose error can grow rapidly with the number of adaptive queries. [T] — [arXiv:1411.2664](https://arxiv.org/abs/1411.2664); [arXiv:1506.02629](https://arxiv.org/abs/1506.02629)
- Blum & Hardt (ICML 2015), the Ladder: a leaderboard mechanism with guarantees in a fully adaptive model, robust to attacks and parameter-free; rate [mem]: leaderboard error $O\big((\log(kn))^{1/3}/n^{1/3}\big)$ for $k$ submissions. [T + E on Kaggle] — [arXiv:1502.04585](https://arxiv.org/abs/1502.04585)
- Recht, Roelofs, Schmidt & Shankar (ICML 2019): new test sets yield accuracy drops of 3–15% (CIFAR-10) and 11–14% (ImageNet), but gains on the original test set translate to larger gains on new sets; drops attributed to harder images (distribution shift), **not adaptivity**. [E] — [arXiv:1902.10811](https://arxiv.org/abs/1902.10811)
- Mania et al. (NeurIPS 2019): models agree far more than their accuracies imply; a non-asymptotic bound accounting for model similarity yields meaningful confidence bounds despite heavy test reuse. [T + E] — [arXiv:1905.12580](https://arxiv.org/abs/1905.12580)

**Contamination**
- Oren et al. (ICLR 2024): provable (p-value) contamination test using exchangeability of benchmark example order—a contaminated model assigns higher likelihood to the canonical order than to shuffles; works for 1.4B models, 1000-example test sets; audit of five public models found "little evidence for pervasive contamination". [T + E] — [arXiv:2310.17623](https://arxiv.org/abs/2310.17623)
- Zhang et al. (NeurIPS 2024), GSM1k: accuracy drops of up to 8% vs. GSM8k for some model families; Spearman r² = 0.36 between a model's probability of generating GSM8k examples and its GSM8k–GSM1k gap; frontier models show minimal overfitting. [E] — [arXiv:2405.00332](https://arxiv.org/abs/2405.00332)

**Error bars / variance**
- Miller (2024): treat eval questions as drawn from a super-population; formulas for standard errors (including clustered SEs), paired differences between models, and power analysis. [statistical methodology] — [arXiv:2411.00640](https://arxiv.org/abs/2411.00640)
- Bowyer et al. (ICML 2025 position): CLT-based intervals "dramatically underestimate uncertainty" for benchmarks below a few hundred items; recommend Bayesian / exact frequentist intervals. [E] — [arXiv:2503.01747](https://arxiv.org/abs/2503.01747)
- Madaan et al. (2024): quantify seed and benchmark variance in LLM evaluation. [E] — [arXiv:2406.10229](https://arxiv.org/abs/2406.10229)

**PPI and LLM-as-judge inference**
- Angelopoulos et al. (Science 2023), PPI: valid CIs for means, quantiles, regression coefficients using ML predictions on unlabeled data plus a labeled rectifier; no assumptions on the predictor; better predictions → smaller intervals. Estimator for a mean: $\hat\theta^{PP}=\frac1N\sum_{j}f(\tilde X_j)-\frac1n\sum_i\big(f(X_i)-Y_i\big)$ [form mem]. PPI++ (Ann. Appl. Stat.) adds power tuning so it never underperforms the classical estimator asymptotically. [T] — [arXiv:2301.09633](https://arxiv.org/abs/2301.09633); [arXiv:2311.01453](https://arxiv.org/abs/2311.01453)
- Boyeau et al. (ICML 2025), AutoEval Done Right: PPI-style unbiased autoevaluation increases effective human-labeled sample size by up to 50% in GPT-4 experiments. [T + E] — [arXiv:2403.07008](https://arxiv.org/abs/2403.07008)
- Chatzi et al. (NeurIPS 2024): prediction-powered rank-sets for LLM rankings with asymptotic coverage; on Chatbot Arena, rank-sets from LLM-judge comparisons alone are often inconsistent with human preferences. Fisch et al. (2024): stratified PPI gives substantially tighter CIs when autorater quality varies by stratum. [T + E] — [arXiv:2402.17826](https://arxiv.org/abs/2402.17826); [arXiv:2406.04291](https://arxiv.org/abs/2406.04291)
- 2025–2026: Feng et al. (ICLR 2026), "Noisy but Valid"—finite-sample Type-I error control for certifying failure rates below a threshold using an imperfect judge with TPR/FPR estimated on a human calibration set; Lee et al. (2025)—bias-corrected judge CIs that remain unbiased under test/calibration shift; Chen et al. (2026)—semiparametric efficiency comparison of PPI vs. measurement-error (Rogan–Gladen) corrections; Arawjo (2026)—PPI versions of rank-based tests and small-sample (N<100) recommendations warning against bootstrap CIs. [T + E] — [arXiv:2601.20913](https://arxiv.org/abs/2601.20913); [arXiv:2511.21140](https://arxiv.org/abs/2511.21140); [arXiv:2601.05420](https://arxiv.org/abs/2601.05420); [arXiv:2609.35815](https://arxiv.org/abs/2609.35815)
- Lamb, Torr & Rudner (2026) certify LLM **judges** themselves with PAC-Bayes (see Q1), complementing PPI's approach of correcting judge bias with human labels. — [arXiv:2611.20818](https://arxiv.org/abs/2611.20818)

### Inferences
- Benchmark "generalization" for LLMs is primarily a shift/contamination problem rather than an adaptive-overfitting problem, by analogy with Recht et al. and Mania et al.; GSM1k shows the effect is model-family dependent. This is an analogy from vision evidence plus one LLM study, not a general theorem.
- PPI/conformal-style tools are now the practical standard for *valid* inference with LLM judges; they need i.i.d. sampling of the human-labeled subset from the same population as the judge-labeled set (or explicit shift correction).

### Gaps
- Exact Thresholdout/Ladder rates were not re-read in the PDFs ([mem]).
- No theorem found bounding the effect of pretraining-corpus contamination on benchmark generalization error; contamination work is detection/testing plus empirical gap measurement.
- Did not cover adaptive-data-analysis results specific to LLM leaderboards (e.g., Chatbot Arena gaming) beyond PPI ranking.

---

## Reference list (arXiv IDs / DOIs verified against metadata this session unless marked)
- Aghajanyan, Zettlemoyer, Gupta (2021) Intrinsic dimensionality explains LM fine-tuning. ACL. arXiv:2012.13255
- Angelopoulos & Bates (2021) Gentle intro to conformal prediction. arXiv:2107.07511
- Angelopoulos, Bates, Candès, Jordan, Lei (2021/2025) Learn then Test. Ann. Appl. Stat. arXiv:2110.01052
- Angelopoulos, Bates, Fisch, Lei, Schuster (2022/2024) Conformal risk control. ICLR. arXiv:2208.02814
- Angelopoulos et al. (2023) Prediction-powered inference. Science. arXiv:2301.09633
- Angelopoulos, Duchi, Zrnic (2023) PPI++. arXiv:2311.01453
- Arawjo (2026) Calibrated inference for small-sample AI evaluation (evalstats). arXiv:2609.35815
- Arunan (2026) Tight sample complexity for LoRA. arXiv:2607.27680
- Badshah, Emami, Sajjad (2026) SCOPE. arXiv:2602.13110
- Barber, Candès, Ramdas, Tibshirani (2023) Conformal prediction beyond exchangeability. Ann. Stat. arXiv:2202.13415
- Ben-David et al. (2010) A theory of learning from different domains. Mach. Learn. DOI:10.1007/s10994-009-5152-4 (DOI from standard knowledge; not re-queried)
- Blum & Hardt (2015) The Ladder. ICML. arXiv:1502.04585
- Bowyer et al. (2025) Don't use the CLT in LLM evals with <few hundred datapoints. ICML. arXiv:2503.01747
- Boyeau et al. (2024) AutoEval done right. arXiv:2403.07008
- Burns et al. (2023) Weak-to-strong generalization. ICML 2024. arXiv:2312.09390
- Charikar, Pabbaraju, Shiragur (2024) Quantifying the gain in W2S. NeurIPS. arXiv:2405.15116
- Chatzi et al. (2024) Prediction-powered ranking of LLMs. NeurIPS. arXiv:2402.17826
- Chen, Shen, Deng, Lei (2025) Conformal tail risk control for LLM alignment. ICML. arXiv:2502.20285
- Chen et al. (2026) Efficient inference for noisy LLM-as-a-judge evaluation. arXiv:2601.05420
- Cherian, Gibbs, Candès (2024) LLM validity via enhanced conformal prediction. NeurIPS. arXiv:2406.09714
- Chidambaram, Seetharaman, Syrgkanis (2024) DPO with unobserved preference heterogeneity. arXiv:2405.15065
- Cohen, Rosenfeld, Kolter (2019) Randomized smoothing. ICML. arXiv:1902.02918
- Du, Hu, Kakade, Lee, Lei (2020/2021) Few-shot learning via learning the representation, provably. ICLR. arXiv:2002.09434
- Dwork et al. (2014/2015) Preserving statistical validity in adaptive data analysis. STOC. arXiv:1411.2664
- Dwork et al. (2015) Generalization in adaptive data analysis and holdout reuse. NeurIPS. arXiv:1506.02629
- Dziugaite et al. (2020/2021) On the role of data in PAC-Bayes bounds. arXiv:2006.10929
- Feng et al. (2026) Noisy but valid. ICLR. arXiv:2601.20913
- Fisch et al. (2024) Stratified PPI. arXiv:2406.04291
- Gao, Schulman, Hilton (2022) Scaling laws for reward model overoptimization. ICML 2023. arXiv:2210.10760
- Gibbs & Candès (2021) Adaptive conformal inference under distribution shift. NeurIPS. arXiv:2106.00170
- Gibbs, Cherian, Candès (2023) Conformal prediction with conditional guarantees. JRSS-B. arXiv:2305.12616
- Huang et al. (2024) χPO: Correcting the mythos of KL-regularization. arXiv:2407.13399
- Ildiz et al. (2024) High-dimensional analysis of knowledge distillation: W2S and scaling laws. ICLR 2025. arXiv:2410.18837
- Im & Li (2024) Can DPO learn diverse human values? NeurIPS. arXiv:2408.03459
- Ju, Li, Zhang (2022) Robust fine-tuning with Hessian-based generalization guarantees. ICML. arXiv:2206.02659
- Khosravi & Huo (2026) Conformal selective acting. arXiv:2605.20270
- Kratsios, Cheng, Lucchi, Sáez de Ocáriz Borde (2025) Sharp generalization bounds for asymmetric randomized LoRA. arXiv:2506.14530
- Kumar et al. (2022) Fine-tuning can distort pretrained features. ICLR. arXiv:2202.10054
- Kumar et al. (2023) Conformal prediction with LLMs for MCQA. arXiv:2305.18404
- Labiad et al. (2025) Tuning without peeking (BBoxER). arXiv:2507.01752
- Lamb, Torr, Rudner (2026) Tight PAC-Bayes guarantees for LLM judges. arXiv:2611.20818
- Lang, Sontag, Vijayaraghavan (2024) Theoretical analysis of W2S generalization. NeurIPS. arXiv:2405.16043
- Lee et al. (2025) How to correctly report LLM-as-a-judge evaluations. arXiv:2511.21140
- Li & Zhang (2021) Improved regularization and robustness for fine-tuning. NeurIPS. arXiv:2111.04578
- Lin et al. (2025) Domain-shift-aware conformal prediction for LLMs. arXiv:2510.05566
- Liu (2026) Sharp sample complexity of KL-regularized RL. arXiv:2611.13480
- Lotfi et al. (2022) PAC-Bayes compression bounds so tight… NeurIPS. arXiv:2211.13609
- Lotfi et al. (2023) Non-vacuous generalization bounds for LLMs. ICML 2024. arXiv:2312.17173
- Madaan et al. (2024) Quantifying variance in evaluation benchmarks. arXiv:2406.10229
- Malladi et al. (2022) A kernel-based view of LM fine-tuning. ICML 2023. arXiv:2210.05643
- Mania et al. (2019) Model similarity mitigates test set overuse. NeurIPS. arXiv:1905.12580
- Mansour, Mohri, Rostamizadeh (2009) Domain adaptation: learning bounds and algorithms. COLT. arXiv:0902.3430
- Maurer, Pontil, Romera-Paredes (2016) Benefit of multitask representation learning. JMLR. arXiv:1505.06279
- Medvedev et al. (2025) W2S even in random feature networks, provably. ICML. arXiv:2503.02877
- Miller (2024) Adding error bars to evals. arXiv:2411.00640
- Mohri & Hashimoto (2024) LMs with conformal factuality guarantees. ICML. arXiv:2402.10978
- Nagarajan & Kolter (2019) Distance from initialization. arXiv:1901.01672
- Oren et al. (2023) Proving test set contamination in black box LMs. ICLR 2024. arXiv:2310.17623
- Pang et al. (2025) Randomized and bootstrapped CRC for LLMs. arXiv:2509.23007
- Pentina & Lampert (2014) PAC-Bayesian bound for lifelong learning. ICML. arXiv:1311.2838
- Quach et al. (2023) Conformal language modeling. ICLR 2024. arXiv:2306.10193
- Rahman et al. (2026) Role-stratified CRC for LLM tool calls. arXiv:2607.24343
- Recht et al. (2019) Do ImageNet classifiers generalize to ImageNet? ICML. arXiv:1902.10811
- Ren et al. (2023) Robots that ask for help (KnowNo). CoRL. arXiv:2307.01928
- Rubashevskii et al. (2026) Adaptive conformal prediction for LLM factuality. arXiv:2604.13991
- Shachaf, Brutzkus, Globerson (2021) Fine-tuning with linear teachers. NeurIPS. arXiv:2107.01641
- Shi et al. (2025) Dichotomy of RLHF and DPO. arXiv:2505.19770
- Shin, Cooper, Sala (2024) W2S through the data-centric lens. ICLR 2025. arXiv:2412.03881
- Somerstep et al. (2024) Transfer learning framework for W2S. ICLR 2025. arXiv:2405.16236
- Song et al. (2024) Importance of online data (HyPO). NeurIPS. arXiv:2406.01462
- Sun, Shen, Ton (2024) Rethinking Bradley–Terry models. arXiv:2411.04991
- Tripuraneni, Jordan, Jin (2020) Theory of transfer learning: task diversity. NeurIPS. arXiv:2006.11650
- Wu & Sahai (2024) Provable W2S via benign overfitting. ICLR 2025. arXiv:2410.04638
- Xie et al. (2024) XPO. arXiv:2405.21046
- Xiong et al. (2023) Iterative preference learning under KL-constraint. ICML 2024. arXiv:2312.11456
- Xu et al. (2025) W2S via Bregman bias–variance decomposition. arXiv:2505.24313
- Xue, Li, Mirzasoleiman (2025) Representations shape W2S. ICML. arXiv:2502.00620
- Yao et al. (2025) Capabilities and limitations of W2S. arXiv:2502.01458
- Yao et al. (2025) W2S and f-divergence. arXiv:2506.03109
- Yin, Ramchandran, Bartlett (2019) Adversarial Rademacher complexity. ICML. arXiv:1810.11914
- Zhang et al. (2024) GSM1k. NeurIPS. arXiv:2405.00332
- Zhao, Ye, Gu, Zhang (2024) Sharp analysis for KL-regularized contextual bandits and RLHF. NeurIPS. arXiv:2411.04625
- Zhu, Alur, Kang (2026) Non-vacuous generalization bounds for RLVR. arXiv:2607.14506
- Zhu, Jordan, Jiao (2023) Principled RLHF from pairwise or K-wise comparisons. ICML. arXiv:2301.11270
- Zollo et al. (2023) Prompt risk control. ICLR 2024. arXiv:2311.13628
