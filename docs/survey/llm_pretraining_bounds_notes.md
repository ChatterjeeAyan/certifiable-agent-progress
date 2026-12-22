# Generalization bounds for LLMs and transformers at pretraining scale

Scope: this slice covers generalization bounds for LLM *pretraining* (next-token prediction) and transformer/SSM capacity bounds, plus scaling-law theory. Fine-tuning, RLHF/RLVR, in-context learning, and agentic bounds belong to other slices; they appear here only where they touch pretraining.

Legend used throughout: **[T]** = proven theorem (as stated in the paper); **[E]** = empirically evaluated bound value; **[H]** = heuristic, conjecture, or fitted trend; **[U]** = not verified against the primary source's full text (abstract/metadata only).

Verification status: I read full text (arXiv PDFs) for Lotfi et al. 2023/24 (2312.17173), Lotfi et al. 2024 (2407.18158), Finzi et al. 2025 (2504.15208), Trauger & Tewari 2024 (2310.13088), and Edelman et al. 2022 (2110.10090). For everything else I worked from abstracts retrieved through OpenAlex/arXiv metadata.

---

## Q1. Lotfi, Finzi, Kuang, Rudner, Goldblum, Wilson — "Non-vacuous generalization bounds for large language models" (arXiv 2312.17173; ICML 2024, PMLR 235)

### Takeaway
This paper gives the first non-vacuous bounds for LLM pretraining. It uses a document-level (iid documents) Occam/finite-hypothesis bound with a Solomonoff-style compression prior, prediction smoothing to bound the otherwise unbounded NLL, and an extreme nonlinear compression scheme (SubLoRA). The bounds are non-vacuous but loose: the best BPD bound is 12.12 against a random-guess level of 15.62. They also apply only to a heavily compressed model whose validation loss is far worse than the uncompressed GPT-2's.

### Cited Findings
- **Bound form [T].** For a countable hypothesis class with prior $P(h)$, iid documents $X_1,\dots,X_m$, and risk bounded in an interval of width $\Delta$, with probability $\ge 1-\delta$:
  $$R(h)\le \hat R(h)+\Delta\sqrt{\frac{\log 1/P(h)+\log 1/\delta}{2m}}\quad\text{(Eq. 1)}.$$
  The prior is the Solomonoff prior $P(h)\le 2^{-K(h\mid A)}$, upper-bounded computably as $\log 1/P(h)\le K(h\mid A)\log 2\le C(h)\log 2+2\log C(h)$, where $C(h)$ is the compressed bit-length of the model. Because these are finite-hypothesis bounds, they "apply to deterministically trained models", unlike standard PAC-Bayes. — [Lotfi et al. 2312.17173 §4.1](https://arxiv.org/abs/2312.17173)
- **Prediction smoothing [T].** The model's next-token distribution is mixed with the uniform distribution, $p_h(x_i\mid x_{<i}) = (1-\alpha)p_\theta(x_i\mid x_{<i})+\alpha/V$, applied autoregressively. The resulting per-document BPD then satisfies $\log_2(V/\alpha)-\Delta\le \mathrm{BPD}(h,X)\le\log_2(V/\alpha)$ with $\Delta=\log_2(1+(1-\alpha)V/\alpha)$, so Eq. (1) applies to NLL. $\alpha$ can be chosen after training. — [2312.17173 §4.3 / App. A.2](https://arxiv.org/abs/2312.17173)
- **Subsampling bound [T].** If the empirical risk is evaluated on $n\ll m$ documents sampled with replacement, then with $s=n/(n+m)$:
  $$R(h)\le \hat{\hat R}(h)+\Delta\sqrt{\frac{\log\frac1{P(h)}+\log\frac1{s\delta}}{2m}}+\Delta\sqrt{\frac{\log\frac1{(1-s)\delta}}{2n}}\quad\text{(Eq. 3)}.$$
  The authors evaluate on $n=10{,}000$ documents. The ACM version states this makes bound computation 900× faster. — [2312.17173 §4.4](https://arxiv.org/abs/2312.17173); [ACM DL abstract](https://dl.acm.org/doi/10.5555/3692070.3693402)
- **SubLoRA [T/E].** The parameterization is $\theta=\theta_0+\mathrm{LoRA}(Pw)$: LoRA applied to pretraining from random init, with the LoRA factors themselves confined to a random linear subspace $P$ of dimension $d$. It is followed by quantization-aware training and arithmetic coding. The bit cost of the hyperparameters ($d$, $r$, $\alpha$, learning rate, quantization levels) is added to $C(h)$. — [2312.17173 §5](https://arxiv.org/abs/2312.17173)
- **What is bounded.** Per-document averaged token metrics: BPD (average NLL per token in bits), and Top-$k$ error averaged over the document's tokens. "Vacuous" means at or above random guessing ($\log_2 V$ BPD; $1-k/V$ Top-$k$). — [2312.17173 §6.2](https://arxiv.org/abs/2312.17173)
- **Numbers, GPT-2 small (124M), OpenWebText, Table 1 [E].**

  | Metric | SubLoRA | LoRA only | Subspace only | Original model | Random guess |
  |---|---|---|---|---|---|
  | Top-1 error bound (%) | 96.41 | 100 | 96.52 | 100 | 99.99 |
  | Top-10 error bound (%) | 77.90 | 84.37 | 79.36 | 100 | 99.98 |
  | Top-100 error bound (%) | 58.34 | 67.26 | 75.95 | 100 | 99.80 |
  | BPD bound | 12.12 | 13.09 | 14.59 | 70.76 | 15.62 |

  Quantization plus arithmetic coding alone, without LoRA or subspace training, gives vacuous bounds. — [2312.17173 Table 1](https://arxiv.org/abs/2312.17173)
- **Validation vs bound, Table 2 [E].** For the SubLoRA model, BPD bound is 12.12 and validation BPD is 10.53 (validation NLL 7.29). The *original* uncompressed model reaches validation BPD 4.35 (NLL 3.01), but its bound is vacuous (70.76). — [2312.17173 Table 2](https://arxiv.org/abs/2312.17173)
- **Scaling the model, Table 3 [E].** BPD / Top-1 / Top-100 bounds by model size: 124M: 12.12 / 96.41 / 58.34; 354M: 11.96 / 95.99 / 58.4; 458M: 11.95 / 96.69 / 58.49; 773M: 12.10 / 96.17 / 59.25; 849M: 12.01 / 96.51 / 58.89. All BPD bounds are non-vacuous and tighter than GPT-2 small's. The paper frames this as "larger models have better generalization bounds and are more compressible". — [2312.17173 §6.4, Table 3](https://arxiv.org/abs/2312.17173)
- **Authors' own limitations.** (i) The bounds treat documents as iid and do not exploit the non-iid token structure. (ii) Computing the bound requires training from scratch with SubLoRA rather than bounding an existing pretrained model. — [2312.17173 Limitations](https://arxiv.org/abs/2312.17173)

### Inferences
- The "larger is better" bound trend in Table 3 is very small (12.12 → ~11.95 BPD). It is better read as "bounds do not get worse with size" than as strong evidence of improvement.
- The bounded hypothesis (SubLoRA, validation BPD 10.53) is a different and much weaker model than the deployed GPT-2 (BPD 4.35). The guarantee certifies that *some* compressible model in the architecture class generalizes non-trivially, not that the deployed model does.

### Gaps
- I did not extract the exact $\alpha$, $d$, or $r$ values used for the best bounds (in the appendices).

---

## Q2. Lotfi, Kuang, Amos, Goldblum, Finzi, Wilson — "Unlocking tokens as data points for generalization bounds on larger language models" (arXiv 2407.18158; NeurIPS 2024)

### Takeaway
Replacing iid documents with a martingale (Azuma) argument over the token stream makes the effective sample size the number of tokens. This makes post-training quantization alone sufficient for non-vacuous bounds on deployed models up to LLaMA2-70B (BPD bound 6.39 against a random-guess level of 14.97). The bounded quantity is weaker than a population risk, though: it is the conditional next-token NLL averaged over the training contexts.

### Cited Findings
- **Bound form [T], Theorem 1.** For a sampled token sequence $x_1,\dots,x_m$ and per-token NLL $-\log_2 p_h(\cdot\mid x_{<i})\in[a,a+\Delta_i]$, with probability $\ge1-\delta$:
  $$\frac1m\sum_{i=1}^m \mathbb{E}\!\left[-\log_2 p_h(X_i\mid x_{<i})\,\middle|\,x_{<i}\right]\le -\frac1m\log_2 p_h(x_{\le m})+\hat\Delta\sqrt{\frac{\log 1/P(h)+\log 1/\delta}{2m}},\qquad \hat\Delta=\sqrt{\tfrac1m\textstyle\sum_i\Delta_i^2}.$$
  $P(h)$ is any prior over a discrete hypothesis space that does not depend on the data. The proof applies Azuma's inequality to the martingale differences $Z_i=\mathbb{E}[R(h,X_i,x_{<i})\mid x_{<i}]-R(h,X_i,x_{<i})$, followed by a prior-weighted union bound. — [2407.18158 §4, App. A.1](https://arxiv.org/abs/2407.18158)
- **What is bounded.** The left side is the expected next-token NLL "under resampling from the data generating process, averaged over the different contexts that have been encountered in the training set". The same bound holds for any bounded risk, such as Top-$k$ error. — [2407.18158 §4](https://arxiv.org/abs/2407.18158)
- **Bounds on pretrained models without retraining [E].** The bound is valid even when the pretraining data is unknown (as with LLaMA), because the bound "do[es] not require for the models to be trained on the same data that the empirical risk is evaluated on". — [2407.18158 §6.2](https://arxiv.org/abs/2407.18158)
  - GPT-2, OpenWebText, post-training quantization only (Table 2), BPD / Top-1 % / Top-100 %: 124M: 7.61 / 74.82 / 26.98; 355M: 8.50 / 79.19 / 32.72; 774M: 10.47 / 89.50 / 44.23. Random guess: 15.62 / 99.99 / 99.80.
  - LLaMA2 with 2-bit QuIP#, Amber dataset (1.2T tokens) (Table 3): 7B: 4.28 / 47.50 / 12.56; 13B: 4.51 / 47.85 / 14.44; 70B: 6.39 / 58.26 / 25.04. Random guess: 14.97 / 99.99 / 99.68. — [2407.18158 Tables 2–3](https://arxiv.org/abs/2407.18158)
- **Compression trade-off [E].** With about 9B tokens, subspace compression no longer helps. Monarch matrices without subspace gave the tightest GPT-2 token-level bound, with LoRA and Kronecker next. Table 1 rows (BPD, Top-1, Top-10, Top-100): Monarch only 7.65 / 75.87 / 47.47 / 28.34; Kronecker+Subspace 10.02 / 88.75 / 67.91 / 47.14. — [2407.18158 §6.1, Table 1](https://arxiv.org/abs/2407.18158)
- **Chat models [E].** LLaMA2-Chat models obtain *worse* next-token bounds than the base models. The authors read this as dialogue fine-tuning hurting next-token generalization. — [2407.18158 §6.2, Table 8](https://arxiv.org/abs/2407.18158)
- **Context length vs Markov chains [E], Table 5.** BPD bound for quantized GPT-2-S at training context 0, 1, 2, 4, 1024: 13.9, 11.1, 9.0, 7.9, 7.6. A sparse $k$-th-order Markov chain at contexts 0, 1, 2, 4: 11.3, 10.5, 15.3, 22.4. So the transformer's bound improves with context while the Markov chain's degrades. — [2407.18158 §6.4](https://arxiv.org/abs/2407.18158)
- **Memorization vs structure [E].** As the model is compressed further, the ability to recall memorized facts degrades faster than the ability to recognize structured patterns. The authors call the former "incompressible tasks that correspond to sheer memorization". — [2407.18158 §6.5](https://arxiv.org/abs/2407.18158)
- **Other domain [E].** Mistral-architecture models (94M–212M) pretrained on Observed Antibody Sequences (vocabulary size 29) achieve non-vacuous token-level bounds (e.g., Mistral 94M BPD bound 1.62 vs random 4.86). — [2407.18158 Table 4](https://arxiv.org/abs/2407.18158)

### Inferences
- Bounds get *worse* with size for GPT-2 (7.61 → 10.47) and LLaMA2 (4.28 → 6.39). Under 2-bit quantization, the complexity term grows faster than the empirical risk shrinks. This partly reverses the "bigger is better" message of Q1. Finzi et al. (Q3) address it by moving to the compute-optimal frontier.
- The left-hand side conditions on training-set contexts. It therefore does not directly certify loss on *new documents*. That gap between "conditional next-token risk on seen prefixes" and "sequence-level population risk" is acknowledged explicitly in Q3.

### Gaps
- I did not verify the full Table 8 (LLaMA1, 3/4-bit variants, Chat numbers).

---

## Q3. Finzi, Kapoor, Granziol, Gu, De Sa, Kolter, Wilson — "Compute-optimal LLMs provably generalize better with scale" (arXiv 2504.15208; ICLR 2025)

### Takeaway
A fully empirical Freedman-type (variance-sensitive) martingale bound decomposes the token-wise generalization gap into a parameters-per-token complexity term, a loss-variance term, a smoothing cost, and a quantization gap. Along the Chinchilla frontier (Pythia 70M–12B on the Pile), N/D is fixed while loss variance and quantization gap shrink, so the bound improves with scale. A prequential-coding argument suggests model information content grows sublinearly, roughly $\propto N^{0.5}$.

### Cited Findings
- **Concentration inequality [T], Theorem 3.1 (empirical Freedman).** Take adapted sequences $X_k$ ($\mathcal F_k$-measurable) and $Y_k$ ($\mathcal F_{k-1}$-measurable) with $A_k=(Y_k-X_k)/\Delta>-1$, and a finite grid $K\subset(0,1)$. With probability $\ge1-\delta$:
  $$\frac1n\sum_{k=1}^n\big(\mathbb E[X_k\mid\mathcal F_{k-1}]-X_k\big)\le \Delta C+\Sigma\sqrt C,\qquad C=\tfrac1n\log\tfrac{|K|}{\delta},$$
  with $\Sigma=\min_{s\in K}\big[\Delta\sqrt{C}(1-s)/s+\tfrac{\Delta}{\sqrt C}\tfrac1n\sum_k v(sA_k)/s\big]$ and $v(x)=x-\log(1+x)$. Here $\Sigma\le2\sqrt{\tfrac1n\sum_k(X_k-Y_k)^2}$, but the minimization form is "a factor of ∼5x smaller". — [2504.15208 §3.1](https://arxiv.org/abs/2504.15208)
- **Main bound [T], Theorem 3.4.** Concatenate the dataset into one stream of $D$ possibly dependent tokens. Let $\hat R_h$ be the empirical token NLL and $R_h=\frac1D\sum_k\mathbb E[R_h(X_k\mid X_{<k})\mid X_{<k}]$. For a quantization $q$ of $h$ with $b$ bits/parameter and a label-smoothed quantized model $s_q$ ($R_{s_q}=(1-\alpha)R_q+\alpha/V$), with probability $1-\delta$:
  $$R_{s_q}\le \hat R_h+\underbrace{C\log V}_{\text{random-guess NLL}}+\underbrace{\Sigma\sqrt C}_{\text{loss variation}}+\underbrace{\sqrt{2C}}_{\text{smoothing cost}}+\underbrace{(\hat R_q-\hat R_h)}_{\text{quantization gap}},\qquad C=\frac{N}{D}\,b\log2+\frac1D\log\frac{|K|}{\delta},$$
  where $\Sigma\le2\sqrt{\frac1D\sum_k\big(R_q(X_k\mid X_{<k})-\mathbb E_{Y_k\sim p_h}R_q(Y_k\mid X_{<k})\big)^2}$. — [2504.15208 §3.4](https://arxiv.org/abs/2504.15208)
- **Back-of-envelope magnitude [H].** With $V=50{,}000$ ($\log V\approx11$), $b=3$, and $N/D=1/20$, $C\approx1/9$. With $\Sigma\sim1/10$ and a quantization gap of about 1/10, $R_{s_q}-\hat R_h\le 11/9+1/30+1.4/3+1/10\approx1.8$ nats/token, against an empirical risk of about 2 nats/token and a vacuity threshold of about 11 nats/token. The random-guess and smoothing terms dominate. — [2504.15208 §3.4](https://arxiv.org/abs/2504.15208)
- **Empirical evaluation [E].** Pythia (70M–12B) checkpoints on the Chinchilla compute-optimal frontier, evaluated on the Pile (the actual training data), GPTQ 4-bit quantization, $\delta=0.01$, $|K|=1000$ grid points. Fig. 2 shows the bound decreasing with scale alongside the empirical loss. Loss variation fits $\Sigma\approx0.27+8337\,N^{-0.54}$. The exact bound values appear only in figures; I could not extract tabulated numbers. — [2504.15208 §4, Fig. 2](https://arxiv.org/abs/2504.15208)
- **Information-transfer / prequential argument [T + H].** The prequential code length bounds the model's information content: $K(h)\log2\lesssim\sum_{k=1}^D\big(R_{h_{k-1}}(X_k\mid X_{<k})-R_{h_D}(X_k\mid X_{<k})\big)$. Fitting Pythia loss curves gives $6\times10^5\cdot N^{0.5\pm0.1}$ ($\propto D^{0.5}$); the Chinchilla-law asymptotics with $\beta=0.37$ give $D^{0.63}$. Parameter counting gives a tighter bound within the Pythia range, but the prequential bound "overtakes it eventually, somewhere around 30B sized models". — [2504.15208 §5, Fig. 3](https://arxiv.org/abs/2504.15208)
- **Quantizability [H].** If the Hessian at the solution is PSD with a fast-decaying spectrum, quantization error should fall with model size. The authors find the spectrum decays fast enough, though it is not always PSD. The QuIP variant needed for a rigorous version is computationally infeasible. — [2504.15208 §5](https://arxiv.org/abs/2504.15208)
- **Stated limitations.** The $\sqrt{2C}$ smoothing term is "pessimistic". The information-transfer argument does not explain *why* complexity is low. The $1/\sqrt N$ loss-variation scaling is unexplained. "Our generalization bounds constrain only the token-wise generalization gap", so the gap to full-sequence generalization "remains to be more fully understood". — [2504.15208 §7](https://arxiv.org/abs/2504.15208)

### Inferences
- Of the three NYU/CMU papers, this is the only one in which the bound tracks a *scaling law* rather than a single number. It still bounds a smoothed, quantized model's token-wise risk on training contexts, not the deployed full-precision model on fresh text.
- The analysis assumes low-epoch, compute-optimal training ($N/D\approx1/20$). Over-trained "inference-optimal" models (smaller $N/D$) would only tighten the bound. Multi-epoch or repeated data needs separate treatment; the paper mentions Muennighoff et al. 2024 but does not analyse it.

### Gaps
- No tabulated bound values for each Pythia size were extractable.
- I found no independent replication of the Pythia bounds.

---

## Q4. Other 2024–2026 work: non-iid next-token bounds, compression views, memorization, contamination

### Takeaway
Beyond the compression line, theory for next-token prediction with dependent data has grown quickly: Rademacher bounds with token dependence (ICML 2025), information-theoretic Markov/mixing bounds (ISIT 2026; arXiv 2609.34731), and bounds under a log-bilinear text model (arXiv 2606.13280). None of these reports non-vacuous numbers for production LLMs. "Language modeling is compression" and memorization-capacity measurements are conceptually adjacent but are not generalization bounds. I found no generalization bound that explicitly accounts for benchmark contamination.

### Cited Findings
- **Li, Jiang, Liu, Zhang, Chen, Zheng (ICML 2025, PMLR 267) [T, U].** Rademacher-complexity analysis of NTP pretraining for decoder-only transformers that "addresse[s]" token dependence. The analysis decomposes into a representation learner and a token predictor, with Frobenius-norm covering bounds for multi-layer multi-head masked decoders. The bounds depend on the number of sequences $N$, maximum length $m$, and parameter count $\Theta$. Experiments are on public datasets; vacuity is not stated in the abstract. — [Li et al. 2025, PMLR v267](https://proceedings.mlr.press/v267/li25ao.html)
- **Kong, Dexheimer, Schmidt-Hieber (arXiv 2606.13280, 2026) [T, U].** Defines a text distribution extending the log-bilinear language model and derives generalization bounds for deep transformers in terms of architecture, vocabulary size, number of documents, and document length. — [arXiv 2606.13280](https://arxiv.org/abs/2606.13280)
- **Kavian, Zaidi, Sefidgaran (ISIT 2026; extended arXiv 2609.34731) [T, U].** Each training sample is a trajectory of an order-τ Markov chain. The paper derives information-theoretic (mutual-information, Donsker–Varadhan + McDiarmid-for-Markov-chains) expected-generalization bounds that depend on memory length and mixing time. A rate–distortion ("lossy compression") refinement handles deterministic algorithms, and explicit bounds are given for linear and self-attention next-token predictors. Experiments on TinyStories and ETTh2 find that longer contexts reduce training loss more than test loss, enlarging the gap. — [ISIT 2026](https://doi.org/10.1109/isit62367.2026.11653692); [arXiv 2609.34731](https://arxiv.org/abs/2609.34731)
- **Madden, Fox, Thrampoulidis (IEEE TIT 2025; arXiv 2405.13718) [T, U].** Matching upper and lower bounds (up to a constant) on next-token-prediction *capacity*: the number of distinct contexts whose next-token distributions a decoder-only transformer can interpolate. Numerical evidence suggests the minimal memorizing parameter count suffices to train to the entropy lower bound. This is a memorization-capacity result, not a generalization bound. — [arXiv 2405.13718](https://arxiv.org/abs/2405.13718)
- **Delétang et al., "Language modeling is compression" (arXiv 2309.10668; ICLR 2024) [E].** Not a bound. It argues for the prediction–compression equivalence (arithmetic coding) as a lens. Chinchilla 70B compresses ImageNet patches to 43.4% and LibriSpeech to 16.4% of raw size, beating PNG (58.5%) and FLAC (30.3%). The paper also notes that compression gives "insights into scaling laws, tokenization, and in-context learning". — [arXiv 2309.10668](https://arxiv.org/abs/2309.10668)
  - The link to bounds: the Occam bound's $\log 1/P(h)$ is a code length, and Finzi et al.'s prequential bound equals the "compressed data minus compressed data given final model" code length. The compression view of Delétang et al. therefore underlies the complexity terms in Q1–Q3. — [2504.15208 §5](https://arxiv.org/abs/2504.15208)
- **Morris, Sitawarin, Guo, Kokhlikyan, Suh, Rush, Chaudhuri, "How much do language models memorize?" (arXiv 2505.24832; PMLR v306, 2026 per OpenAlex) [E, U].** Separates "unintended memorization" (information about the specific dataset) from generalization (information about the data-generating process). Estimates GPT-style capacity at about 3.6 bits per parameter. Models memorize until capacity fills, after which unintended memorization falls and they begin to generalize. Hundreds of models from 500K to 1.5B parameters. — [arXiv 2505.24832](https://arxiv.org/abs/2505.24832)
- **Schwarzschild, Feng, Maini, Lipton, Kolter, Adversarial Compression Ratio (arXiv 2404.15146; NeurIPS 2024) [E, U].** Defines a training string as memorized if a prompt much shorter than the string elicits it. This is a compression-based memorization metric rather than a bound. — [arXiv 2404.15146](https://arxiv.org/abs/2404.15146)
- **Contamination.** Searches surfaced empirical contamination studies, e.g. "Soft contamination means benchmarks test shallow generalization" (arXiv 2602.12413, 2026), but no formal generalization bound covering train/test overlap in LLM evaluation. — [OpenAlex search result: arXiv 2602.12413](https://arxiv.org/abs/2602.12413)
- **Adjacent post-training result (other slice) [E, U].** Zhu, Alur, Kang (arXiv 2607.14506, 2026) report the first non-vacuous PAC-Bayes compression bounds for parameter-efficient RLVR fine-tuning at billion-parameter scale. They use Gumbel-max reparameterization of token sampling and TinyLoRA plus quantization. Their bounds "exceed the accuracy of the base model by 9-51%" and lie within 6–11% of fine-tuned accuracy. — [arXiv 2607.14506](https://arxiv.org/abs/2607.14506)

### Inferences
- Combining Morris et al.'s ≈3.6 bits/parameter capacity with the Chinchilla ratio of about 20 tokens/parameter gives roughly 0.18 bits of storable dataset-specific information per training token. That is the same order as Finzi et al.'s complexity term $C=(N/D)\,b\log 2$ with $b\approx3$–4. This is my own rough consistency check **[H]**, not a result from either paper.
- Memorization and the compression bounds coexist. Q2 shows memorized facts are exactly what is lost under the compression that makes bounds tight. The bounds certify the compressible "structure" part of the loss, not verbatim recall.

### Gaps
- I could not access full text for Li et al. 2025, Kong et al. 2026, or Kavian et al. 2026. Their exact rates (e.g., dependence on $m$, $N$, mixing time) and any numerical bound values are unverified.
- No formal treatment of contamination, or of extractable memorization (Carlini et al.) as a quantity inside a bound, was found.

---

## Q5. Transformer- and SSM-specific capacity bounds

### Takeaway
Norm-based covering and Rademacher bounds for attention have moved from logarithmic dependence on context length $T$ (Edelman et al. 2022), to length-independent bounds (Trauger & Tewari 2024; Truong 2024), to sharper offset-Rademacher, rank-aware, and spectrum-adaptive post-hoc bounds (2026). These are uniform-convergence bounds with norm constraints and are not evaluated as non-vacuous on real LLMs. Analogous covering-number bounds now exist for SSMs and selective SSMs (Mamba).

### Cited Findings
- **Edelman, Goel, Kakade, Zhang, "Inductive biases and variable creation in self-attention mechanisms" (arXiv 2110.10090; ICML 2022) [T].** Bounded-norm transformers "create sparse variables": a single head can represent a sparse function of the input with sample complexity scaling only logarithmically in context length. — [arXiv 2110.10090](https://arxiv.org/abs/2110.10090)
  - Key covering bound (Cor. 4.5): for inputs with $\|X^{(i)\top}\|_{2,\infty}\le B_X$,
    $$\log N_\infty(\mathcal F_{\text{tf-head}};\varepsilon)\lesssim (L_\sigma B_X)^2\frac{\big((B^{2,1}_V)^{2/3}+(B^{2,1}_{QK}B_V)^{2/3}\big)^3}{\varepsilon^2}\log(mT).$$
    $T$ enters only via $\log(mT)$ because the $N_\infty$ covering of linear classes scales logarithmically in the number of points (Zhang 2002). — [2110.10090 Thm 4.2, Cor 4.5, Lemma 4.6](https://arxiv.org/abs/2110.10090)
- **Trauger & Tewari, "Sequence length independent norm-based generalization bounds for transformers" (arXiv 2310.13088; AISTATS 2024, PMLR 238) [T].** Using a covering number for bounded linear maps of the form $C/\epsilon^2$, the single-layer Rademacher complexity (Thm 4.1) is
  $$O\!\Big(B_wB_{W_c}L_\sigma B_{W_v}\Big[\tfrac{2B_x^2\sqrt C}{\sqrt m}\big(1+\ln\tfrac{\sqrt m}{2B_x\sqrt C}\big)+B_x\sqrt{\tfrac{\ln(2d)}m}\Big]\Big),$$
  with no dependence on sequence length. Only $W_{QK}$ needs covering. Multi-head adds a linear factor $H$; multi-layer reworks Edelman et al.'s Thm A.17. — [2310.13088 §4](https://arxiv.org/abs/2310.13088)
- **Truong, "On generalisation error bounds for transformers" (arXiv 2410.11500, 2024) [T, U].** New covering bounds for linear classes under various norm and rank constraints give single-layer bounds that are sequence-length independent and decay at $O(1/\sqrt n)$ rather than $O(\log n/\sqrt n)$, with explicit rank dependence. — [arXiv 2410.11500](https://arxiv.org/abs/2410.11500)
- **Li, Hu, Lian, Tian, Peng, Zhang, Li, "Sharper generalization bounds for Transformer" (arXiv 2603.21541, 2026) [T, U].** Offset-Rademacher excess-risk bounds for single- and multi-layer transformers "achiev[ing] optimal convergence rates up to constant factors", with rank- and norm-based covering. Extends to sub-Gaussian features and heavy-tailed distributions. — [arXiv 2603.21541](https://arxiv.org/abs/2603.21541)
- **Sakai & Imaizumi, "Spectrum-adaptive generalization bounds for trained deep transformers" (arXiv 2605.07297, 2026) [T, U].** Post-hoc bounds in layerwise Schatten quantities of the QK, V, and FFN matrices, with Schatten indices selected after training. On BERT-based proxies, the complexity proxies grow more slowly with depth and width than norm-based proxies. These are proxy comparisons, not non-vacuous bound values. — [arXiv 2605.07297](https://arxiv.org/abs/2605.07297)
- **Lintilhac & Shaikh, "A sharper picture of generalization in transformers" (arXiv 2605.20988, 2026) [T, U].** A PAC-Bayes alternative to Rademacher analysis on Boolean domains, using flat minima for sparse low-degree Fourier spectra. Yields a "non-vacuous generalization bound" for an *idealized* low-sharpness learner and a formal account of why chain-of-thought helps on high-degree targets. — [arXiv 2605.20988](https://arxiv.org/abs/2605.20988)
- **Li, Ildiz, Papailiopoulos, Oymak, "Transformers as algorithms" (arXiv 2301.07067; ICML 2023) [T].** ICL generalization bounds via algorithmic stability for iid prompts and dynamical-system trajectories. This is relevant to ICL (another slice) but uses transformer stability rather than parameter counting. — [arXiv 2301.07067](https://arxiv.org/abs/2301.07067)
- **Length generalization.** Yang, Bergsträßer, Zetzsche, Chiang, Lin (PMLR v306, 2026; arXiv 2603.02238) prove that **no computable length-generalization bound exists** for C-RASP with two layers, and hence for transformers. Computable bounds exist for the positive fragment, which is equivalent to fixed-precision transformers, but with exponential length complexity, shown to be optimal [T, U]. — [arXiv 2603.02238](https://arxiv.org/abs/2603.02238)
- **Furuya, de Hoop, Peyré (arXiv 2609.35055, 2026) [T, U].** Length-independent ERM bound for causal transformers on Hölder-regular token sequences, with rate $O((\log\log N/\log N)^{\beta/(d+2)})$ (very slow) and no maximum-length factor. — [arXiv 2609.35055](https://arxiv.org/abs/2609.35055)
- **SSMs.**
  - Liu & Li (ICML 2024, arXiv 2405.02670): data-dependent bound coupling SSM parameters with the temporal dependencies of the training sequences, used to design initialization scaling and a regularizer [T, U]. — [arXiv 2405.02670](https://arxiv.org/abs/2405.02670)
  - Honarpisheh, Bozdag, Camps, Sznaier (NeurIPS 2025; arXiv 2502.01473): covering-number bound for *selective* SSMs (Mamba's core), built on transformer analyses. The spectral abscissa of the continuous-time state matrix governs stability and length generalization. Evaluated on a synthetic majority task, IMDb, and ListOps [T, U]. — [arXiv 2502.01473](https://arxiv.org/abs/2502.01473)

### Inferences
- These capacity bounds give rates and architectural dependencies (on $T$, $H$, depth, norms, ranks) but none is reported non-vacuous at GPT-2 or larger scale. The only non-vacuous LLM numbers come from the compression/Occam line (Q1–Q3).
- The Yang et al. impossibility result means some guarantees (length extrapolation) cannot be computed at all in the worst case. This is a qualitatively different kind of limit from looseness.

### Gaps
- I could not verify the exact rates in Li et al. 2026, Sakai & Imaizumi 2026, or Honarpisheh et al. 2025 beyond their abstracts.
- I found no bound specific to Mamba-scale pretrained models with reported numeric values.

---

## Q6. Scaling-law theory vs generalization bounds

### Takeaway
Scaling-law theory (Sharma & Kaplan; Bahri et al.; Maloney et al.; Paquette et al.; Lin et al.) derives *exact asymptotics or Θ-rates* of test loss in solvable models, such as random features or linear regression with power-law spectra. These are average-case risk characterizations under distributional assumptions, not high-probability, assumption-light upper bounds on a trained network. Finzi et al. 2025 is the main attempt to connect the two by deriving a scaling law for the bound itself.

### Cited Findings
- **Sharma & Kaplan (arXiv 2004.10802, 2020) [H/T in model].** If networks effectively regress on a data manifold of intrinsic dimension $d$, then $L\propto N^{-\alpha}$ with $\alpha\approx4/d$ for cross-entropy and MSE. Tested in teacher/student settings, CNNs, and GPT-type LMs. — [arXiv 2004.10802](https://arxiv.org/abs/2004.10802)
- **Bahri, Dyer, Kaplan, Lee, Sharma, "Explaining neural scaling laws" (arXiv 2102.06701; PNAS 2024) [T in model + E].** Identifies four regimes (variance-limited vs resolution-limited, each in dataset size and model size). Variance-limited scaling follows from a well-behaved infinite-data or infinite-width limit; resolution-limited scaling from resolving a smooth data manifold, or from kernel spectra at large width, with a conjectured duality of exponents. — [arXiv 2102.06701](https://arxiv.org/abs/2102.06701)
- **Maloney, Roberts, Sully, "A solvable model of neural scaling laws" (arXiv 2210.16859, 2022) [T in model].** A joint generative-data and random-feature model solved in the large-$N$, large-$P$ limit. Power-law data spectra extended by nonlinear features become power-law test loss. Explains equiparameterization optimality and the plateau when the spectral power law has finite extent. — [arXiv 2210.16859](https://arxiv.org/abs/2210.16859)
- **Paquette, Paquette, Xiao, Pennington, "4+3 phases of compute-optimal neural scaling laws" (arXiv 2405.15074; NeurIPS 2024) [T].** A three-parameter model (data complexity, target complexity, parameter count) trained with one-pass SGD on MSE. Derives loss curves at all iteration counts, compute-optimal parameter counts, and 4 phases plus 3 subphases, with phase boundaries set by model capacity, optimizer noise, and feature embedding. — [arXiv 2405.15074](https://arxiv.org/abs/2405.15074)
- **Lin, Wu, Kakade, Bartlett, Lee, "Scaling laws in linear regression: compute, parameters, and data" (arXiv 2406.08466; NeurIPS 2024) [T].** Sketched linear model with $M$ parameters, one-pass SGD on $N$ samples, Gaussian prior, power-law spectrum of degree $a>1$. Reducible test error is $\Theta(M^{-(a-1)}+N^{-(a-1)/a})$. The variance term that grows with $M$ is dominated by the others because of SGD's implicit regularization, which reconciles scaling laws with classical bias–variance intuition. — [arXiv 2406.08466](https://arxiv.org/abs/2406.08466)
  - **Follow-up: Lin, Wu, Bartlett (arXiv 2506.08415; NeurIPS 2025) [T].** Multi-pass SGD achieves $\Theta(M^{1-b}+L^{(1-b)/a})$ with $L\lesssim N^{a/b}$ iterations, versus $\Theta(M^{1-b}+N^{(1-b)/a})$ for one pass, so data reuse improves scaling in data-constrained regimes. — [arXiv 2506.08415](https://arxiv.org/abs/2506.08415)
  - OpenAlex also lists 2026 extensions (precision scaling, SignSGD, multi-epoch "larger datasets can be repeated more"). I did not verify their contents.
- **Arora, Jurafsky, Potts, Goodman, "Bayesian scaling laws for in-context learning" (arXiv 2410.16531, 2024) [H/E].** ICL approximates a Bayesian learner, giving interpretable ICL scaling laws fit on GPT-2 models. — [arXiv 2410.16531](https://arxiv.org/abs/2410.16531)
- **Bridge [T + H].** Finzi et al. decompose test loss into irreducible error, approximation gap, and generalization gap. They argue that, at least in the low-epoch regime, the generalization gap for LLMs "tends to be extremely small compared to the other two terms, making the Chinchilla scaling laws possible", and they bound that gap. — [2504.15208 §2](https://arxiv.org/abs/2504.15208)

### Inferences
- Scaling-law theories explain the *approximation and optimization* part of the loss curve under strong assumptions (power-law spectra, linear or random-feature models, one-pass SGD). Bounds explain the *train–test gap* under weak assumptions. In one-pass pretraining the gap is tiny, so explaining scaling laws is mostly *not* a generalization-bound problem. That changes with data reuse (Lin et al. 2025) or over-training.

### Gaps
- I found no work proving a scaling-law-matching *upper bound* for a trained transformer on natural text.

---

## Q7. Honest gaps and critiques

### Takeaway
All non-vacuous LLM pretraining bounds to date certify a compressed, smoothed, often quantized surrogate model, on token-level NLL or top-$k$ error, conditional on training contexts (in the token-level versions). None certifies downstream task performance of the deployed full-precision model. The tightest bounds remain far from the empirical loss in absolute terms.

### Cited Findings
- **Bounded model ≠ deployed model.**
  - Q1 bounds a SubLoRA model with validation BPD 10.53, versus 4.35 for the original. — [2312.17173 Table 2](https://arxiv.org/abs/2312.17173)
  - Q2 bounds 2-bit QuIP# quantized and prediction-smoothed models (but these do "generate high-quality text"). — [2407.18158](https://arxiv.org/abs/2407.18158)
  - Q3 bounds a label-smoothed, quantized $s_q$, and pays the quantization gap explicitly. — [2504.15208 Thm 3.4](https://arxiv.org/abs/2504.15208)
- **Which loss.** Q1: per-document average BPD and Top-$k$ error under iid documents. Q2/Q3: token-wise conditional expected risk averaged over training contexts. Finzi et al. concede that the bounds "constrain only the token-wise generalization gap" and that sequence-level generalization "remains to be more fully understood". — [2504.15208 §7](https://arxiv.org/abs/2504.15208)
- **Tightness.**
  - LLaMA2-7B: BPD bound 4.28 and Top-1 error bound 47.50%. Top-1 error bounds in Q1 are about 96%. — [2407.18158 Table 3](https://arxiv.org/abs/2407.18158); [2312.17173 Table 1](https://arxiv.org/abs/2312.17173)
  - Finzi et al.'s illustrative calculation gives a gap bound of about 1.8 nats on a training loss of about 2 nats, dominated by the $C\log V$ and $\sqrt{2C}$ terms. — [2504.15208 §3.4](https://arxiv.org/abs/2504.15208)
- **Scale trend reverses with naïve quantization.** At fixed 2-bit quantization, bounds worsen from LLaMA2-7B to 70B (4.28 → 6.39 BPD). Improvement with scale (Q3) needs the compute-optimal frontier, where $N/D$ is constant. — [2407.18158 Table 3](https://arxiv.org/abs/2407.18158); [2504.15208](https://arxiv.org/abs/2504.15208)
- **Downstream performance.** None of the pretraining-bound papers bounds benchmark accuracy. Finzi et al. note only that capabilities "increase monotonically as the next token prediction loss … decreases" for most tasks, an empirical regularity rather than a bound. — [2504.15208 §1](https://arxiv.org/abs/2504.15208)
- **Data-provenance assumption.** Q2's LLaMA bounds hold without knowledge of the pretraining data, because the bound requires the evaluation sequence to be sampled independently of the hypothesis choice. Validity then depends on the Amber evaluation data being a fresh sample from the target process. — [2407.18158 §6.2](https://arxiv.org/abs/2407.18158)
- **Fundamental limits.** No computable length-generalization bounds exist for (two-layer C-RASP) transformers. — [arXiv 2603.02238](https://arxiv.org/abs/2603.02238)

### Inferences
- **Status by result type.** The proven theorems (Q1–Q3 bound forms) are standard and sound: Occam/union bound plus Hoeffding, Azuma, or Freedman. The open issues are in the hypotheses. (i) In token-level bounds the "population" is a conditional resampling over training prefixes. (ii) The bounded model is a surrogate. (iii) The prior must be fixed before seeing the evaluation data, which is non-trivial when hyperparameters are searched; the authors encode hyperparameters in $C(h)$.
- **Possible conflict with Q2.** The Q2 numbers (LLaMA2 bounds computed on Amber, a different corpus than LLaMA2's unknown training data) mean the "empirical risk" there is closer to a held-out risk. A Q2 bound on a non-training corpus is closer to a test-set bound with a complexity penalty than to a train-to-test generalization bound. The report writer may want to flag this subtlety. This is my interpretation **[H]**, not the authors' framing.
- **Open problems.**
  - Sequence-level and downstream bounds.
  - Bounds for the full-precision deployed model without a smoothing or quantization surrogate.
  - Explaining the Hessian-decay and loss-variance $N^{-1/2}$ trends.
  - Multi-epoch and synthetic-data regimes.
  - Contamination-aware bounds.

### Gaps
- No critique paper specifically targeting the Lotfi/Finzi bounds was found in my searches. The critiques above are the authors' own stated limitations plus my analysis.

---

## Reference list

1. Lotfi, S., Finzi, M., Kuang, Y., Rudner, T.G.J., Goldblum, M., Wilson, A.G. Non-Vacuous Generalization Bounds for Large Language Models. ICML 2024 (PMLR 235). arXiv:2312.17173.
2. Lotfi, S., Kuang, Y., Amos, B., Goldblum, M., Finzi, M., Wilson, A.G. Unlocking Tokens as Data Points for Generalization Bounds on Larger Language Models. NeurIPS 2024. arXiv:2407.18158.
3. Finzi, M., Kapoor, S., Granziol, D., Gu, A., De Sa, C., Kolter, J.Z., Wilson, A.G. Compute-Optimal LLMs Provably Generalize Better With Scale. ICLR 2025. arXiv:2504.15208.
4. Delétang, G., Ruoss, A., Duquenne, P.-A., Catt, E., Genewein, T., Mattern, C., Grau-Moya, J., et al. Language Modeling Is Compression. ICLR 2024. arXiv:2309.10668.
5. Edelman, B.L., Goel, S., Kakade, S., Zhang, C. Inductive Biases and Variable Creation in Self-Attention Mechanisms. ICML 2022. arXiv:2110.10090.
6. Trauger, J., Tewari, A. Sequence Length Independent Norm-Based Generalization Bounds for Transformers. AISTATS 2024 (PMLR 238). arXiv:2310.13088.
7. Truong, L.V. On Generalisation Error Bounds for Transformers. arXiv:2410.11500 (2024).
8. Li, Y., Hu, T., Lian, Z., Tian, W., Peng, Y., Zhang, H., Li, Z. Sharper Generalization Bounds for Transformer. arXiv:2603.21541 (2026).
9. Sakai, M., Imaizumi, M. Spectrum-Adaptive Generalization Bounds for Trained Deep Transformers. arXiv:2605.07297 (2026).
10. Lintilhac, P., Shaikh, S. A Sharper Picture of Generalization in Transformers. arXiv:2605.20988 (2026).
11. Li, Y., Ildiz, M.E., Papailiopoulos, D., Oymak, S. Transformers as Algorithms: Generalization and Stability in In-context Learning. ICML 2023. arXiv:2301.07067.
12. Li, Z., Jiang, X., Liu, L., Zhang, X., Chen, H., Zheng, F. On the Generalization Ability of Next-Token-Prediction Pretraining. ICML 2025 (PMLR 267). https://proceedings.mlr.press/v267/li25ao.html (arXiv id not retrieved).
13. Kong, I., Dexheimer, N., Schmidt-Hieber, J. Generalization Bounds for Transformer-Based Next-Token Prediction in a Language Model. arXiv:2606.13280 (2026).
14. Kavian, M., Zaidi, A., Sefidgaran, M. Generalization Analysis of Next-Token Prediction Learning Algorithms. ISIT 2026, DOI 10.1109/isit62367.2026.11653692; extended: Information-Theoretic Analysis of Next-Token Prediction under Markovian Data, arXiv:2609.34731.
15. Madden, L., Fox, C., Thrampoulidis, C. Next-Token Prediction Capacity: General Upper Bounds and a Lower Bound for Transformers. IEEE Trans. Inf. Theory 2025, DOI 10.1109/tit.2025.3584013. arXiv:2405.13718.
16. Yang, A., Bergsträßer, P., Zetzsche, G., Chiang, D., Lin, A.W. Length Generalization Bounds for Transformers. PMLR 306 (2026). arXiv:2603.02238.
17. Furuya, T., de Hoop, M.V., Peyré, G. Universality and Generalization of Causal Transformers Across Context Lengths. arXiv:2609.35055 (2026).
18. Liu, F., Li, Q. From Generalization Analysis to Optimization Designs for State Space Models. ICML 2024 (PMLR 235). arXiv:2405.02670.
19. Honarpisheh, A., Bozdag, M., Camps, O., Sznaier, M. Generalization Error Analysis for Selective State-Space Models Through the Lens of Attention. NeurIPS 2025. arXiv:2502.01473.
20. Sharma, U., Kaplan, J. A Neural Scaling Law from the Dimension of the Data Manifold. arXiv:2004.10802 (2020).
21. Bahri, Y., Dyer, E., Kaplan, J., Lee, J., Sharma, U. Explaining Neural Scaling Laws. PNAS 2024. arXiv:2102.06701.
22. Maloney, A., Roberts, D.A., Sully, J. A Solvable Model of Neural Scaling Laws. arXiv:2210.16859 (2022).
23. Paquette, E., Paquette, C., Xiao, L., Pennington, J. 4+3 Phases of Compute-Optimal Neural Scaling Laws. NeurIPS 2024. arXiv:2405.15074.
24. Lin, L., Wu, J., Kakade, S.M., Bartlett, P.L., Lee, J.D. Scaling Laws in Linear Regression: Compute, Parameters, and Data. NeurIPS 2024. arXiv:2406.08466.
25. Lin, L., Wu, J., Bartlett, P.L. Improved Scaling Laws in Linear Regression via Data Reuse. NeurIPS 2025. arXiv:2506.08415.
26. Arora, A., Jurafsky, D., Potts, C., Goodman, N.D. Bayesian Scaling Laws for In-Context Learning. arXiv:2410.16531 (2024).
27. Morris, J.X., Sitawarin, C., Guo, C., Kokhlikyan, N., Suh, G.E., Rush, A.M., Chaudhuri, K. How Much Do Language Models Memorize? arXiv:2505.24832 (PMLR 306, 2026 per OpenAlex).
28. Schwarzschild, A., Feng, Z., Maini, P., Lipton, Z.C., Kolter, J.Z. Rethinking LLM Memorization through the Lens of Adversarial Compression. NeurIPS 2024. arXiv:2404.15146.
29. Zhu, Y., Alur, R., Kang, D. Non-vacuous Generalization Bounds for Reinforcement Learning with Verifiable Rewards. arXiv:2607.14506 (2026) (post-training; for cross-reference).

Venue notes: venues for items 19, 25, and 27 were inferred from OpenAlex DOIs and PMLR volume metadata (10.52202/085713 = NeurIPS 2025 proceedings; PMLR 306 = 2026 proceedings) and were not checked on the conference pages.
