# Capacity bounds: VC, norm/margin, NTK, interpolation, and their critiques (slice notes for "Generalization bounds for LLMs and agents")

Scope note: this slice covers *uniform-convergence / capacity-type* bounds (VC/pseudo-dimension, Rademacher, covering numbers, norm- and margin-based, compression-as-capacity), the NTK / two-layer overparameterized regime, the interpolation regime (benign / tempered overfitting, double descent), and the critiques of these bounds. PAC-Bayes, information-theoretic, stability, and LLM-specific compression bounds (e.g. Dziugaite & Roy 2017; Lotfi et al. 2022/2023) are covered by other slices and only cross-referenced here.

Labels used: **[Thm]** proven theorem; **[Emp]** empirically evaluated bound value or correlation; **[Heur]** conjecture/heuristic/interpretation; **[Unverified]** a detail I could not confirm from the primary source in this session (normally recalled from the paper and flagged for the writer). All arXiv IDs below were checked against the arXiv API in this session unless explicitly flagged. Inequalities are written in a standard simplified form (constants and log factors suppressed). Where the shape of an inequality is reconstructed from my knowledge of the paper and not from text retrieved in this session, it is marked [Unverified-form].

---

## Q1. VC-dimension bounds for neural nets and why they are vacuous for overparameterized models

### Takeaway
For piecewise-linear (ReLU) networks the VC/pseudo-dimension is now known almost exactly, $\Theta(WL\log W)$ up to the $\log(W/L)$ vs $\log W$ gap, where $W$ is the number of weights and $L$ the depth. Because this is at least the parameter count, the resulting bounds $\sqrt{\mathrm{VCdim}/n}$ are vacuous whenever $W \gg n$, which covers every modern vision model and LLM. Any explanation of generalization in this regime therefore has to be scale-sensitive (norms, margins, compression) or algorithm/data-dependent.

### Cited Findings
- **[Thm]** Bartlett, Harvey, Liaw & Mehrabian (2017 arXiv; JMLR 2019) prove that for ReLU nets with $W$ weights and $L$ layers, $\mathrm{VCdim} = O(WL\log W)$, and give examples with $\mathrm{VCdim}=\Omega(WL\log(W/L))$. In terms of the number $U$ of nonlinear units they get the tight bound $\Theta(WU)$. These results extend to arbitrary piecewise-linear activations and to pseudodimension. — [arXiv:1703.02930](https://arxiv.org/abs/1703.02930)
- **[Thm]** The same paper sets out how depth dependence varies with the activation: none for piecewise-constant, linear for piecewise-linear, and at most quadratic for general piecewise-polynomial activations. — [arXiv:1703.02930](https://arxiv.org/abs/1703.02930)
- **[Thm, standard]** The resulting uniform bound has the form $L_{\mathcal D}(h)\le \hat L_S(h) + \tilde O\big(\sqrt{WL\log W/n}\big)$ for every $h$ in the class. It is distribution-free and assumes iid data and a bounded loss [Unverified-form: the standard VC → generalization conversion, not restated in the abstract].
- **[Emp/Heur]** Bounds that scale with parameter count $p$ are $O(p/n)$-type and "vacuous" when $p\gg n$. This is the motivation stated by later compression-bound work. — [Suzuki et al. ICLR 2020, arXiv:1909.11274](https://arxiv.org/abs/1909.11274)
- **[Emp/Heur]** Dziugaite, Drouin et al. (2020) note that it is "widely appreciated" that VC-based worst-case theories cannot explain empirical performance, and that most proposed bounds are numerically vacuous when evaluated. — [arXiv:2010.11924](https://arxiv.org/abs/2010.11924)
- **[Heur]** A 2026 survey-style related-work section summarizes VC-dimension bounds as "intractable or vacuous for deep neural networks". — [Bazinet, Zantedeschi & Germain 2026, arXiv:2602.23128](https://arxiv.org/abs/2602.23128)
- **[Emp]** The empirical root of the vacuity critique: standard CNNs trained with SGD and unchanged hyperparameters fit completely random labels on CIFAR-10 (and random labels were also tested on ImageNet). Any measure that is the same for real and random labels therefore cannot explain generalization. — [Zhang et al., CACM 64(3):107–115, 2021, DOI:10.1145/3446776](https://dl.acm.org/doi/10.1145/3446776); original [arXiv:1611.03530](https://arxiv.org/abs/1611.03530)

### Inferences
- For an LLM with $W\sim10^{9}$–$10^{12}$ parameters, any VC-type bound that is at least linear in $W$ needs $n\gg W$ *independent* examples before it says anything. Treating tokens as iid samples is itself questionable (they are dependent), so VC bounds are not a viable route for LLMs. They remain relevant as lower-bound / expressivity statements and for small models only.
- The near-tight lower bound shows the vacuity is not a proof artefact. The class really can shatter $\sim WL\log W$ points, so any non-vacuous bound must restrict to a data/algorithm-dependent subclass.

### Gaps
- I found no 2024–2026 paper that substantively improves VC bounds for transformers specifically. Some work bounds transformer VC/pseudo-dimension for expressivity purposes, but I did not verify any specific result.

---

## Q2. Rademacher / covering-number / norm / margin bounds (2015–2026)

### Takeaway
From 2015 to 2020 the field replaced parameter counts with products and sums of weight norms divided by the margin. Examples are spectral norms times $(2,1)$-norm corrections, Frobenius norms with $\sqrt{\text{depth}}$ dependence, path norms, distance from initialization, and data-dependent Jacobian norms. These bounds track some qualitative trends, such as being larger for random labels, but evaluated on real networks they remain vacuous by many orders of magnitude: reported values of roughly $10^4$–$10^{15}$ on VGG-19/CIFAR-10. They also sometimes correlate *negatively* with test error. Work from 2021–2026 extended the template to convolutions with weight sharing, sparse/compositional networks, low-rank layers, and transformers (sequence-length-independent, offset-Rademacher, spectrum-adaptive). Only the sparse-network bounds of Galanti et al. (2023) are reported as "almost non-vacuous", and only on simple problems.

### Cited Findings

**Foundational norm-based capacity (Neyshabur et al.)**
- **[Thm]** Neyshabur, Tomioka & Srebro (COLT 2015), "Norm-Based Capacity Control in Neural Networks", bound the Rademacher complexity of nets whose layers have bounded group/Frobenius norm, and introduce path-norm-type capacity. — [arXiv:1503.00036](https://arxiv.org/abs/1503.00036)
- **[Thm]** Their Frobenius-norm bound has an exponential depth factor, $O\big(2^{D}\prod_{d=1}^{D}\|W_d\|_F/\sqrt m\big)$, as restated in a later comparison. — [OpenReview SJzwvoCqF7 (ICLR 2019 submission)](https://openreview.net/pdf?id=SJzwvoCqF7)
- **[Emp/Heur]** Neyshabur, Bhojanapalli, McAllester & Srebro (NeurIPS 2017), "Exploring Generalization in Deep Learning", compare norm, margin and sharpness measures as explanations, including on random-label experiments. — [arXiv:1706.08947](https://arxiv.org/abs/1706.08947)
- **[Thm]** Neyshabur, Bhojanapalli & Srebro (ICLR 2018) give a PAC-Bayes-derived margin bound in terms of "the product of the spectral norm of the layers and the Frobenius norm of the weights". — [arXiv:1707.09564](https://arxiv.org/abs/1707.09564)
  - Form [Unverified-form]: for depth $d$, width $h$, inputs of norm $\le B$ and margin $\gamma$,
    $$L_0(f_w)\le \hat L_\gamma(f_w)+\tilde O\Bigg(\sqrt{\frac{B^2d^2h\ln(dh)\,\prod_i\|W_i\|_2^2\sum_i\frac{\|W_i\|_F^2}{\|W_i\|_2^2}+\ln\frac{dn}{\delta}}{\gamma^2 n}}\Bigg).$$
- **[Thm]** Neyshabur, Li, Bhojanapalli, LeCun & Srebro (2018 arXiv; ICLR 2019) introduce a "unit-wise capacity" measure for two-layer ReLU nets. Their bound is tighter and "correlates with the behavior of test error with increasing network sizes", and they prove a matching Rademacher lower bound. — [arXiv:1805.12076](https://arxiv.org/abs/1805.12076)
  - Form [Unverified-form]: roughly $\tilde O\big(\|V\|_F(\|U-U_0\|_F+\|U_0\|_2)/(\gamma\sqrt n)+\sqrt{h/n}\big)$, where $U_0$ is the initialization and $h$ the hidden width. The key feature is the dependence on distance from initialization.

**Spectrally-normalized margin bound (Bartlett, Foster & Telgarsky 2017)**
- **[Thm]** This is a multiclass margin bound that scales with the margin-normalized "spectral complexity": the product of the layers' spectral norms times a correction factor. — [arXiv:1706.08498](https://arxiv.org/abs/1706.08498), NeurIPS 30:6240–6249
  - Form (standard statement, [Unverified-form] for constants): with probability $1-\delta$, for margin $\gamma>0$,
    $$\Pr[\arg\max_j f(x)_j\neq y]\le \hat R_\gamma(f)+\tilde O\!\left(\frac{\|X\|_F\,R_{\mathcal A}}{\gamma n}\ln W+\sqrt{\frac{\ln(1/\delta)}{n}}\right),$$
    $$R_{\mathcal A}=\Big(\prod_{i=1}^{L}\rho_i\|A_i\|_\sigma\Big)\Big(\sum_{i=1}^{L}\frac{\|A_i^\top-M_i^\top\|_{2,1}^{2/3}}{\|A_i\|_\sigma^{2/3}}\Big)^{3/2}.$$
    Here $\rho_i$ are the activations' Lipschitz constants and $M_i$ are reference matrices (e.g. the initialization). Assumptions: iid data, a Lipschitz network, and a ramp loss.
- **[Emp]** Evaluated on AlexNet trained with SGD on MNIST and CIFAR-10 with true and random labels, "the bound, the Lipschitz constants, and the excess risks are all in direct correlation". The paper reports correlation, not a non-vacuous value. — [arXiv:1706.08498](https://arxiv.org/abs/1706.08498)

**Size-independent bounds (Golowich, Rakhlin & Shamir)**
- **[Thm]** Rademacher bounds under per-layer norm constraints improve the depth dependence and, under extra assumptions, are "fully independent of the network size (both depth and width)". COLT 2018; journal version in *Information and Inference* 9(2):473–504, 2020. — [arXiv:1712.06541](https://arxiv.org/abs/1712.06541) [journal pagination recalled, not verified this session]
  - Form [Unverified-form]: $\mathcal R_n(\mathcal F)\lesssim B\big(\prod_j M_F(j)\big)\sqrt{d}/\sqrt n$. This replaces the $2^d$ factor of Neyshabur 2015 with $\sqrt d$. There is also a depth-independent $\tilde O(n^{-1/4})$-type rate under Schatten/spectral control.
- **[Heur]** The bound is criticized as not computable in practice because it "require[s] the input space to be bounded". — [arXiv:2602.23128](https://arxiv.org/abs/2602.23128)

**Compression-based bounds (Arora, Ge, Neyshabur & Zhang, ICML 2018)**
- **[Thm]** If the trained net $f$ is $(\gamma,S)$-compressible into a net $g_A$ with $q$ (discretized) parameters, then the *compressed* net satisfies $L_0(g_A)\le\hat L_\gamma(f)+\tilde O(\sqrt{q/n})$ [Unverified-form]. The compression relies on measured "noise stability" properties (layer cushion, interlayer smoothness) and extends to conv nets. — [arXiv:1802.05296](https://arxiv.org/abs/1802.05296); [IAS pdf](https://www.ias.edu/sites/default/files/math/csdm/2017-2018/AroraGeNeZh2018.pdf)
- **[Emp]** The authors claim bounds "orders of magnitude better in practice" than prior PAC-Bayes/margin bounds, which at the time did not beat naive parameter counting. Reported compression rates go "as low as 1% in later layers". — [arXiv:1802.05296](https://arxiv.org/abs/1802.05296); [IAS pdf](https://www.ias.edu/sites/default/files/math/csdm/2017-2018/AroraGeNeZh2018.pdf)
- **[Emp]** The bound is still vacuous. A later paper estimates the Arora et al. bound on VGG-19 at "roughly of order $10^5$", and notes that their per-layer "effective number of parameters" can exceed the true count (more than 4× in layers 4 and 6). — [arXiv:2001.05070](https://arxiv.org/abs/2001.05070)
- **[Emp]** Suzuki et al. report the per-layer counts for VGG-19 on CIFAR-10 as original vs. Arora et al.: layer 4, 147,456 vs 644,654; layer 6, 589,824 vs 3,457,882. — [arXiv:1808.08558](https://arxiv.org/abs/1808.08558)
- **[Thm]** Limitation: the bound applies to the compressed net, not the original. Suzuki et al. (ICLR 2020) give a "compression based bound for non-compressed network". — [arXiv:1909.11274](https://arxiv.org/abs/1909.11274)
- **[Thm]** Hsu, Ji, Telgarsky & Wang (ICLR 2021) show that a high-complexity network can inherit the small bound of its distillation, assuming well-behaved data augmentation. — [arXiv:2104.05641](https://arxiv.org/abs/2104.05641)

**Numerical comparison on VGG-19 / CIFAR-10 (orders of magnitude)**
- **[Emp]** An ICLR 2019 submission compared bounds on the same VGG-19 trained on CIFAR-10. It reports its own bound at $10^4$–$10^5$, versus $10^8$–$10^9$ for Bartlett et al. 2017 and Neyshabur et al. 2017, and $10^{14}$–$10^{15}$ for Golowich et al. — [OpenReview SJzwvoCqF7](https://openreview.net/pdf?id=SJzwvoCqF7) [Unverified: authorship and acceptance status of this submission were not confirmed in this session. The numbers are from the retrieved PDF text.]

**Convolutional nets (Long & Sedghi 2020; Ledent et al. 2021)**
- **[Thm]** Long & Sedghi (ICLR 2020) bound conv-net generalization in terms of training loss, number of parameters, the loss's Lipschitz constant, and distance from initialization. The bounds are independent of the number of input pixels and of feature-map height/width, and they take weight-tying into account. — [arXiv:1905.12600](https://arxiv.org/abs/1905.12600); [OpenReview](https://openreview.net/forum?id=r1e_FpNFDr)
  - Form [Unverified-form]: $\tilde O\Big(\sqrt{W(\sum_i\|K_i-K_i^0\|_\sigma+\log(\cdot))/n}\Big)$. This is parameter-counting with a log-scale dependence on distance from initialization.
- **[Emp]** They compare their bounds with measured generalization gaps for a 10-layer all-convolutional net on CIFAR-10 while varying hyperparameters. — [OpenReview pdf](https://openreview.net/pdf?id=r1e_FpNFDr) [Unverified: I could not retrieve whether the reported bound values were below 1.]
- **[Thm]** Ledent, Mustafa, Lei & Kloft get bounds with only logarithmic dependence on the number of classes. Their weight-sharing analysis counts each convolutional filter once, and they show the bounds are asymptotically tight (up to logs) as weights approach initialization. — [arXiv:1905.12430](https://arxiv.org/abs/1905.12430)

**Data-dependent / Lipschitz-augmentation bounds (Wei & Ma 2019)**
- **[Thm]** Norm-only Rademacher bounds depend exponentially on depth through the product of matrix norms, and lower bounds show this is unavoidable without data-dependent properties. Wei & Ma instead use the empirical norms of hidden layers and of inter-layer Jacobians, giving bounds polynomial in depth when these quantities are small. This covers feedforward nets and RNNs. NeurIPS 2019. — [arXiv:1905.03684](https://arxiv.org/abs/1905.03684)
- **[Heur]** Later work groups Wei & Ma, Long & Sedghi, Ledent et al. and Pinto et al. among bounds that "depend on intractable universal constants". — [arXiv:2602.23128](https://arxiv.org/abs/2602.23128)

**Sparse / low-rank networks (2023–2025)**
- **[Thm+Emp]** Galanti, Xu, Galanti & Poggio (NeurIPS 2023) bound Rademacher complexity for compositionally sparse ReLU nets, including CNNs, using filter norms instead of Toeplitz-matrix norms. The bounds "may be orders of magnitude better than standard norm-based generalization bounds". Empirically they are "almost non-vacuous" on "various simple classification problems". — [arXiv:2301.12033](https://arxiv.org/abs/2301.12033); [NeurIPS 2023 pdf](https://proceedings.neurips.cc/paper_files/paper/2023/file/8493e190ff1bbe3837eca821190b61ff-Paper-Conference.pdf)
- **[Heur]** Bazinet et al. 2026 nevertheless characterize norm-based bounds as "generally vacuous", citing Galanti et al. 2023b. — [arXiv:2602.23128](https://arxiv.org/abs/2602.23128)
- **[Thm]** Pinto, Rangamani & Poggio (2024) use Maurer's chain rule for Gaussian complexity to show that low-rank layers prevent rank/dimension factors from multiplying across layers. This gives bounds for rank- and spectral-norm-constrained networks. — [arXiv:2411.13733](https://arxiv.org/abs/2411.13733) [Unverified: venue, which citing papers date to Feb 2025, possibly ALT 2025.]

**Transformer / attention norm-based bounds (2021–2026)**
- **[Thm]** Edelman, Goel, Kakade & Zhang (ICML 2022) show that bounded-norm transformers "create sparse variables": a single self-attention head can represent a sparse function of the sequence with sample complexity "scaling only logarithmically with the context length". The proof uses covering numbers. — [arXiv:2110.10090](https://arxiv.org/abs/2110.10090)
- **[Thm]** Trauger & Tewari (AISTATS 2024, PMLR v238:1405–1413) give norm-based transformer bounds with no dependence on input sequence length, proved through three new covering-number bounds for bounded linear maps. The bounds also cover masked-token prediction training. They contrast "parameter counting" bounds, which have the form $O(dk\log(B_xB_w))/n$ with norms inside a log, against norm-based bounds that "work well with implicit regularization". — [arXiv:2310.13088](https://arxiv.org/abs/2310.13088)
- **[Thm]** Truong (2024) derives improved covering numbers for linear classes and single-layer transformer bounds that are sequence-length-independent and decay at $O(1/\sqrt n)$ rather than $O(\log n/\sqrt n)$. — [arXiv:2410.11500](https://arxiv.org/abs/2410.11500)
- **[Thm]** Mousavi-Hosseini, Sanford, Wu & Erdogdu (2025) prove a statistical separation on a $q$-sparse token-regression model: transformers adapt to dynamic sparsity, while feedforward and recurrent nets need larger sample complexity. For RNNs, a norm lower bound $\|U\|_F\ge\tilde\Omega(N)$ means norm-based bounds cannot give sample complexity independent of context length $N$. — [arXiv:2503.11272](https://arxiv.org/abs/2503.11272)
- **[Thm]** Li, Hu, Lian, Tian et al. (Mar 2026) use offset Rademacher complexity to get excess-risk bounds "that achieve optimal convergence rates up to constant factors" for single-/multi-head and multi-layer transformers. — [arXiv:2603.21541](https://arxiv.org/abs/2603.21541)
- **[Thm]** Sakai & Imaizumi (May 2026) note that existing transformer norm bounds "impose fixed norm constraints specified a priori and can exhibit unfavorable exponential dependence on depth". They derive *post hoc*, spectrum-adaptive bounds in terms of layerwise Schatten quantities of the query-key, value and feed-forward matrices, for a simplified multi-layer transformer class. — [arXiv:2605.07297](https://arxiv.org/abs/2605.07297)
- **[Thm]** Henry, Rizvi-Martel & Hahn (Oct 2026) give quantitative bounds for multi-layer transformers that treat in-distribution and length generalization as two separate axes ("A Few Long Strings can Beat Many Short Ones"). — [arXiv:2610.35715](https://arxiv.org/abs/2610.35715)
- **[Heur]** A 2025 positional-encoding paper notes that transformer generalization bounds "depend on input norm bounds" and that worst-case Rademacher bounds "can be loose". — [arXiv:2506.06398](https://arxiv.org/pdf/2506.06398) [Unverified: title and authors not checked.]

**Other recent bounds billed as non-vacuous (context for the "tightest" question)**
- **[Emp]** Golikov (2024) gives *a priori* bounds (no training required) that become non-vacuous for networks close to linear. — [arXiv:2407.06765](https://arxiv.org/abs/2407.06765)
- **[Emp]** Than & Phan (2025) claim an exactly computable, data-dependent bound applied to unmodified trained models that is non-vacuous on all evaluated networks, including ImageNet-scale models with about 600M parameters. It becomes non-vacuous once $n$ exceeds roughly $10^4$. — [arXiv:2503.07325](https://arxiv.org/abs/2503.07325)
  - **Conflict:** Bazinet et al. (2026) describe Than & Phan as providing "vacuous generalization guarantees for trained models that depend on a partition of the input space". — [arXiv:2602.23128](https://arxiv.org/abs/2602.23128). The writer should present both readings.

### Inferences
- The common structure is $\text{gap}\lesssim \text{(norm-product or compressed size)}/(\gamma\sqrt n)$. Products of per-layer norms grow geometrically with depth, which explains the $10^8$–$10^{15}$ magnitudes. Compression- and sparsity-aware variants cut this by several orders of magnitude, but on standard CNNs that is still not enough to fall below 1.
- For transformers, the 2023–2026 progress removes explicit dependence on sequence length and hidden dimension, and gives optimal *rates* in $n$. These are rate/asymptotic statements on simplified architectures (single layer, or a simplified multi-layer class). I found no paper evaluating such a norm bound numerically on a real pretrained LLM and getting a non-vacuous value.

### Gaps
- I could not retrieve the exact numerical bound values (bound vs. test error) for Galanti et al. 2023, Long & Sedghi 2020, or BFT 2017 from primary text in this session. Only the qualitative claims ("almost non-vacuous", "correlates") are verified.
- I did not verify the precise theorem statements (constants, log factors) of the 2026 transformer bounds (2603.21541, 2605.07297, 2610.35715) beyond their abstracts.

---

## Q3. Neural tangent kernel / overparameterized two-layer bounds; mean-field

### Takeaway
In the lazy/NTK regime, very wide networks trained by (S)GD from random initialization have width-independent generalization bounds controlled by a data-dependent kernel quantity, $\sqrt{y^\top (H^\infty)^{-1}y/n}$. This quantity separates true labels from random labels on MNIST/CIFAR. The cost is that the guarantee is only as good as a kernel (random-feature) predictor, which does not capture the feature learning that matters for LLMs.

### Cited Findings
- **[Thm]** Jacot, Gabriel & Hongler (NeurIPS 2018) introduce the NTK and show that in the infinite-width limit gradient descent training is kernel regression with a fixed kernel. — [arXiv:1806.07572](https://arxiv.org/abs/1806.07572)
- **[Thm]** Allen-Zhu, Li & Song (2018) give a convergence theory for overparameterized deep nets. This is the optimization side underpinning NTK-regime generalization results. — [arXiv:1811.03962](https://arxiv.org/abs/1811.03962)
- **[Thm+Emp]** Arora, Du, Hu, Li & Wang (ICML 2019) analyze a 2-layer ReLU net trained by GD from random initialization. They explain why training on random labels is slower, and give a generalization bound "independent of network size, using a data-dependent complexity measure" that "distinguishes clearly between random labels and true labels on MNIST and CIFAR". — [arXiv:1901.08584](https://arxiv.org/abs/1901.08584)
  - Form [Unverified-form]: for width $m\ge\mathrm{poly}(n,1/\lambda_0,1/\delta)$, with $H^\infty$ the infinite-width Gram (NTK) matrix and $\lambda_0=\lambda_{\min}(H^\infty)>0$,
    $$L_{\mathcal D}^{0\text{-}1}(f_{W(k)})\le\sqrt{\frac{2\,y^\top(H^\infty)^{-1}y}{n}}+O\Big(\sqrt{\tfrac{\log(n/(\lambda_0\delta))}{n}}\Big).$$
- **[Thm]** Cao & Gu (NeurIPS 2019) show that the expected 0-1 loss of a wide ReLU net trained by SGD is bounded by the training loss of a "neural tangent random feature" (NTRF) model plus $\tilde O(n^{-1/2})$, independent of width, and connect the result to the NTK. — [arXiv:1905.13210](https://arxiv.org/abs/1905.13210)
- **[Thm]** Mei & Montanari (2019) give exact asymptotics for random-features regression, including double descent. This is the kernel/linearized baseline for the interpolation analyses in Q4. — [arXiv:1908.05355](https://arxiv.org/abs/1908.05355)
- **[Heur]** Bartlett, Montanari & Rakhlin's Acta Numerica survey (vol. 30:87–201, 2021) is the standard reference connecting the linear/NTK regime, implicit regularization and benign overfitting. — [arXiv:2103.09177](https://arxiv.org/abs/2103.09177); [DOI:10.1017/S0962492921000027](https://doi.org/10.1017/S0962492921000027)

### Inferences
- NTK bounds are non-vacuous in principle for wide two-layer nets, but they "explain" generalization only to the extent that the trained net behaves like its linearization. Fine-tuning of pretrained LLMs is sometimes argued to be close to the lazy regime, but that is a heuristic link that is not established in the sources I retrieved. [Heur]

### Gaps
- I did not retrieve primary sources for mean-field (e.g. Mei–Montanari–Nguyen 2018, Chizat–Bach 2018) generalization bounds in this session, so mean-field results are not covered with citations here.
- I found no reported numerical value of the Arora et al. 2019 bound on full CIFAR-10. Only the qualitative random-vs-true-label separation is verified.

---

## Q4. Interpolation regime: benign overfitting, double descent, min-norm interpolation, tempered overfitting

### Takeaway
Exact interpolation of noisy labels can be consistent ("benign") in high-dimensional linear and kernel settings, provided the data covariance has many small directions relative to $n$. Uniform convergence restricted to low-norm interpolators can recover this, which partly answers Nagarajan & Kolter. Real neural networks are argued to sit mostly in an intermediate "tempered" regime. Since 2022, benign-overfitting results have been extended to two-layer nets, single-head attention, ViTs and in-context learning of trained transformers, all in stylized data models.

### Cited Findings
- **[Emp/Thm]** Belkin, Hsu, Ma & Mandal (PNAS 2019) describe the "double descent" risk curve reconciling interpolation with the bias-variance trade-off. — [arXiv:1812.11118](https://arxiv.org/abs/1812.11118); [DOI:10.1073/pnas.1903070116](https://doi.org/10.1073/pnas.1903070116)
- **[Emp]** Nakkiran et al. (2019) report deep double descent in model size, epochs and data ("where bigger models and more data hurt"). — [arXiv:1912.02292](https://arxiv.org/abs/1912.02292)
- **[Thm]** Hastie, Montanari, Rosset & Tibshirani give precise asymptotics for ridgeless least-squares interpolation. — [arXiv:1903.08560](https://arxiv.org/abs/1903.08560). Muthukumar et al. show when interpolating noisy data is harmless in regression. — [arXiv:1903.09139](https://arxiv.org/abs/1903.09139)
- **[Thm]** Bartlett, Long, Lugosi & Tsigler (PNAS 2020) characterize when the minimum-norm interpolator in linear regression has near-optimal risk, in terms of two effective ranks of the covariance. Overparameterization is essential: the number of unimportant directions must "significantly exceed the sample size". — [arXiv:1906.11300](https://arxiv.org/abs/1906.11300)
  - Form [Unverified-form]: with $r_k(\Sigma)=\sum_{i>k}\lambda_i/\lambda_{k+1}$, $R_k(\Sigma)=(\sum_{i>k}\lambda_i)^2/\sum_{i>k}\lambda_i^2$ and $k^*=\min\{k:r_k(\Sigma)\ge bn\}$, the excess risk is
    $$\lesssim \|\theta^*\|^2\|\Sigma\|\max\Big\{\sqrt{\tfrac{r_0(\Sigma)}{n}},\tfrac{r_0(\Sigma)}{n}\Big\}+\sigma^2\Big(\tfrac{k^*}{n}+\tfrac{n}{R_{k^*}(\Sigma)}\Big).$$
    Overfitting is benign iff $r_0(\Sigma)=o(n)$, $k^*/n\to0$ and $n/R_{k^*}(\Sigma)\to0$.
- **[Thm]** Koehler, Zhou, Sutherland & Srebro (NeurIPS 2021) prove a uniform-convergence guarantee over *interpolators* in a hypothesis class in terms of its Gaussian width (Gaussian data). It recovers BLLT for min-$\ell_2$-norm interpolators and gives new consistency for min-$\ell_1$ (basis pursuit), showing "how norm-based generalization bounds can explain ... benign overfitting, at least in some settings". — [arXiv:2106.09276](https://arxiv.org/abs/2106.09276); predecessor Zhou, Sutherland & Srebro 2020 [arXiv:2006.05942](https://arxiv.org/abs/2006.05942)
- **[Thm]** Negrea, Dziugaite & Roy (ICML 2020), "In Defense of Uniform Convergence", bound an interpolating predictor's risk through derandomized/denoised surrogates that *do* lie in classes with tight uniform bounds. This is applied to Nagarajan–Kolter-type and Bartlett-et-al.-type examples. — [arXiv:1912.04265](https://arxiv.org/abs/1912.04265)
- **[Emp/Thm]** Mallinar et al. (NeurIPS 2022) argue that many real interpolators, including neural networks, are neither benign nor catastrophic but "tempered": modest training noise causes nonzero, finite excess test risk. They study this first in kernel (ridge) regression. — [arXiv:2207.06569](https://arxiv.org/abs/2207.06569)
- **[Thm]** Frei, Chatterji & Bartlett (COLT 2022) prove benign overfitting for two-layer nonlinear (smoothed leaky ReLU) nets trained by GD on logistic loss with noisy linear data. They call it the first benign-overfitting guarantee not relying on an effectively linear/kernel predictor. — [arXiv:2202.05928](https://arxiv.org/abs/2202.05928)
- **[Thm]** Kornowski, Yehudai & Shamir (2023) show that for 2-layer ReLU nets the regime goes from tempered in 1-D to benign in high dimension. — [arXiv:2305.15141](https://arxiv.org/abs/2305.15141). Joshi, Vardi & Srebro study noisy interpolation with shallow univariate ReLU nets. — [arXiv:2307.15396](https://arxiv.org/abs/2307.15396)
- **[Thm] Transformers:**
  - Magen et al. (2024), benign overfitting in single-head attention. — [arXiv:2410.07746](https://arxiv.org/abs/2410.07746)
  - Jiang, Huang, Zhang & Suzuki (2024), a ViT-style softmax-attention + FC model trained by GD with benign/harmful regimes depending on SNR. — [arXiv:2409.19345](https://arxiv.org/abs/2409.19345)
  - Frei & Vardi (ICLR 2025), trained linear-attention transformer classifiers generalize and exhibit benign overfitting *in-context*. — [Weizmann record](https://weizmann.elsevierpure.com/en/publications/trained-transformer-classifiers-generalize-and-exhibit-benign-ove/)
  - Zhang, Ding, Fu & Zhang (Apr 2026), benign overfitting under adversarial training of simplified ViTs. — [arXiv:2604.19724](https://arxiv.org/abs/2604.19724)
- **[Heur]** Sterkenburg, Herrmann & Romeijn (2026) argue philosophically that appeals to simplicity among interpolators leave an "explanatory gap". In their account classical theory is not contradicted, because its antecedents (a simple class) are simply not met. — [arXiv:2608.03386](https://arxiv.org/abs/2608.03386)

### Inferences
- Interpolation-regime theory is the strongest rigorous account of why capacity can exceed $n$ without catastrophe. It is mostly *asymptotic and exact-risk* rather than a computable high-probability certificate for a given trained model. For LLMs, which are trained for roughly one epoch on trillions of tokens and do not interpolate pretraining data, the benign-overfitting lens is most relevant to fine-tuning, in-context learning, and memorization of rare facts. [Heur]

### Gaps
- No source retrieved here quantifies how "tempered" real LLM fine-tuning is.
- The Frei & Vardi arXiv id was not verified in this session.

---

## Q5. Critiques: rethinking generalization, uniform-convergence impossibility, large-scale measure studies, sharpness failures, implicit bias

### Takeaway
Three lines of critique now constrain the whole capacity programme.
1. Empirical: networks fit random labels, so class capacity alone cannot explain generalization.
2. Large-scale correlation studies: norm/spectral measures often correlate negatively with generalization, sharpness/PAC-Bayes measures do best, but none is robust across interventions. Even reparametrization-invariant sharpness fails for modern transformers.
3. Formal impossibility results: two-sided uniform convergence over the set of GD outputs can be provably vacuous (Nagarajan–Kolter). No bound that depends only on the training set and the hypothesis can be uniformly tight in the overparameterized setting (Gastpar et al.).

### Cited Findings
- **[Emp]** Zhang, Bengio, Hardt, Recht & Vinyals (ICLR 2017; CACM 2021): "Deep neural networks easily fit random labels". SGD with unchanged hyperparameters fits random labels perfectly, and explicit regularizers are neither necessary nor sufficient. Rademacher complexity is noted as closely resembling their randomization test. — [arXiv:1611.03530](https://arxiv.org/abs/1611.03530); [CACM fulltext](https://m-cacm.acm.org/magazines/2021/3/250713-understanding-deep-learning-still-requires-rethinking-generalization/fulltext); [DOI:10.1145/3446776](https://dl.acm.org/doi/pdf/10.1145/3446776)
- **[Emp]** CACM 2021 adds that AlexNet with weight decay "fails to converge on random labels", and that SGD on linear models converges to small-norm solutions (implicit regularization). — [CACM](https://cacm.acm.org/research/understanding-deep-learning-still-requires-rethinking-generalization/); [CACM fulltext](https://m-cacm.acm.org/magazines/2021/3/250713-understanding-deep-learning-still-requires-rethinking-generalization/fulltext)
- **[Emp+Thm]** Nagarajan & Kolter (NeurIPS 2019):
  - Existing uniform-convergence bounds "can increase with the training dataset size" in practice.
  - They construct overparameterized linear classifiers and neural nets trained by GD where (two-sided) uniform convergence, even restricted to the set of GD outputs with test error $<\epsilon$, gives only a vacuous guarantee "larger than $1-\epsilon$" [last phrase Unverified: abstract truncated in retrieval].

  — [arXiv:1902.04742](https://arxiv.org/abs/1902.04742)
- **[Thm]** Partial rebuttals: Negrea et al. 2020 (surrogates/derandomization) — [arXiv:1912.04265](https://arxiv.org/abs/1912.04265); Koehler et al. 2021 (uniform convergence of interpolators) — [arXiv:2106.09276](https://arxiv.org/abs/2106.09276); Zhou et al. 2020 — [arXiv:2006.05942](https://arxiv.org/abs/2006.05942)
- **[Emp]** Jiang, Neyshabur, Mobahi, Krishnan & Bengio (ICLR 2020), "Fantastic Generalization Measures and Where to Find Them": they study 40+ complexity measures over 10,000+ CNNs with systematically varied hyperparameters, using a conditional-independence/causal framework. — [arXiv:1912.02178](https://arxiv.org/abs/1912.02178)
  - "Sharpness-based measures such as PAC-Bayesian bounds ... perform the best overall". "Many norm-based measures not only perform poorly, but negatively correlate with generalization specifically when the optimization procedure injects some stochasticity." The spectral-norm-product bound (BFT-like) is singled out. — [arXiv pdf](https://arxiv.org/pdf/1912.02178)
  - One spectral-type measure is negatively correlated ($\tau=-0.553$) with network depth, while path norm captures depth properly. — [arXiv pdf](https://arxiv.org/pdf/1912.02178)
- **[Emp]** Dziugaite, Drouin, Neal, Rajkumar, Caballero, Wang, Mitliagkas & Roy (NeurIPS 2020), "In Search of Robust Measures of Generalization", show that average-correlation methodology can hide failures and propose robust (worst-case over environments) evaluation. A later survey summarizes their finding as: some PAC-Bayes/sharpness measures look good on average but "are not robust, and all of them fail for a significant number of experiments". — [arXiv:2010.11924](https://arxiv.org/abs/2010.11924); [survey arXiv:2012.04115](https://arxiv.org/pdf/2012.04115)
- **[Thm]** Gastpar, Nachum, Shafer & Weinberger (2023; ICLR 2024 [venue Unverified]), "Fantastic Generalization Measures are Nowhere to be Found":
  - For bounds depending only on the training set and learned hypothesis (e.g. margin bounds), they "prove mathematically that no such bound can be uniformly tight in the overparameterized setting".
  - For bounds that also depend on the algorithm (e.g. stability), they show a trade-off between the algorithm's accuracy and the bound's tightness [the trade-off clause is Unverified: abstract truncated in retrieval].

  — [arXiv:2309.13658](https://arxiv.org/abs/2309.13658)
- **[Emp]** Andriushchenko, Croce, Müller, Hein & Flammarion (ICML 2023) test reparametrization-invariant (adaptive) sharpness:
  - Settings: from-scratch ImageNet/CIFAR-10 training with ViTs and ConvNets, plus CLIP fine-tuning on ImageNet and BERT fine-tuning on MNLI.
  - "sharpness does not correlate well with generalization but rather with some training parameters like the learning rate".
  - Correlation is much lower for ViTs, and sharpness correlates negatively with OOD error in some cases.

  — [arXiv:2302.07011](https://arxiv.org/abs/2302.07011); [PMLR v202](https://proceedings.mlr.press/v202/andriushchenko23a/andriushchenko23a.pdf)
- **[Emp]** Follow-up (2025): transformer symmetries "obscure" sharpness. A Riemannian "geodesic sharpness" gives stronger correlation on large ViTs and language models, but the *sign* of the correlation varies by setting. — [arXiv:2505.05409](https://arxiv.org/html/2505.05409)
- **[Emp]** A 2026 benchmark under covariate shift finds that the in-distribution rankings of Jiang et al. do not carry over cleanly. — [arXiv:2602.01718](https://arxiv.org/html/2602.01718v1) [Unverified: authors.]
- **[Thm/Heur] Implicit bias:** Vardi's survey reviews implicit bias of GD (max-margin, low-rank, min-norm) as the leading candidate for which data/algorithm-dependent subclass to bound. — [arXiv:2208.12591](https://arxiv.org/abs/2208.12591). Zhang et al. CACM: SGD on linear models converges to minimum-norm solutions. — [CACM](https://m-cacm.acm.org/magazines/2021/3/250713-understanding-deep-learning-still-requires-rethinking-generalization/fulltext)
- **[Heur]** Trauger & Tewari argue that norm-based (not parameter-counting) bounds are the ones compatible with implicit regularization of SGD. — [arXiv:2310.13088](https://arxiv.org/pdf/2310.13088)

### Inferences
- Gastpar et al. formalize what Jiang et al. and Dziugaite et al. found empirically. Any *hypothesis-and-sample-only* capacity bound (margins, norms, sharpness evaluated at the solution) must be loose for some distribution/algorithm pairs once the class can interpolate. Future tight bounds therefore need to use the algorithm (stability, PAC-Bayes posteriors from SGD, information-theoretic), the data distribution, or held-out/unlabeled data (e.g. disagreement-based certificates such as [arXiv:2602.23128](https://arxiv.org/abs/2602.23128)).
- For LLMs this implies that capacity bounds based on weight norms or sharpness of the pretrained model are unlikely to be tight on their own. Compression/description-length arguments (other slice) have so far been the only route to non-vacuous LLM numbers.

### Gaps
- I did not retrieve the NeurIPS 2020 "Predicting Generalization in Deep Learning" competition results in detail.
- Gastpar et al.'s exact formal definition of "overparameterized setting" was not checked.

---

## Q6. Tightest known capacity-type bound value reported for a real deep net

### Takeaway
Purely capacity/uniform-convergence bounds (VC, spectral/Frobenius-norm margin, Golowich-type) have never been non-vacuous on a standard deep net trained on CIFAR-10 or ImageNet. Reported magnitudes on VGG-19/CIFAR-10 range from roughly $10^4$ to $10^{15}$. The closest results are:
- Galanti et al. 2023's sparse-network norm bounds, "almost non-vacuous" on simple classification problems;
- compression-style bounds of order about $10^5$ (Arora et al. 2018, as estimated by others);
- recent data-dependent bounds on unmodified models (Than & Phan 2025, claimed non-vacuous up to about 600M parameters, disputed).

Genuinely non-vacuous numbers at ImageNet and LLM scale come from PAC-Bayes/compression bounds on *compressed or stochastic* surrogates (other slice).

### Cited Findings
- **[Emp]** VGG-19 on CIFAR-10: about $10^8$–$10^9$ (Bartlett et al. 2017; Neyshabur et al. 2017), about $10^{14}$–$10^{15}$ (Golowich et al.), and about $10^4$–$10^5$ for the improved bound of that submission. — [OpenReview SJzwvoCqF7](https://openreview.net/pdf?id=SJzwvoCqF7)
- **[Emp]** Arora et al. 2018's compression bound on VGG-19 is "roughly of order $10^5$". — [arXiv:2001.05070](https://arxiv.org/abs/2001.05070)
- **[Emp]** Galanti et al. 2023 report sparse norm bounds that are "almost non-vacuous ... in various simple classification problems" and "relatively tight estimations". — [arXiv:2301.12033](https://arxiv.org/abs/2301.12033); [ACM DL](https://dl.acm.org/doi/10.5555/3666122.3667965). A CBMM memo restates this as norm-based Rademacher bounds that "approach non-vacuity". — [CBMM memo 151](https://cbmm.mit.edu/sites/default/files/publications/CBMM-Memo-151.pdf)
- **[Emp]** Golikov 2024: a priori bounds non-vacuous for nearly-linear networks. — [arXiv:2407.06765](https://arxiv.org/abs/2407.06765)
- **[Emp, contested]** Than & Phan 2025: non-vacuous on ImageNet-scale models with about 600M parameters, without modifying the model. — [arXiv:2503.07325](https://arxiv.org/abs/2503.07325). Called vacuous by [arXiv:2602.23128](https://arxiv.org/abs/2602.23128).
- **[Emp, cross-ref]** Non-capacity bounds for comparison (other slices):
  - Dziugaite & Roy 2017, non-vacuous PAC-Bayes for small MNIST nets — [arXiv:1703.11008](https://arxiv.org/abs/1703.11008); [description](https://arxiv.org/pdf/2407.06765)
  - Zhou et al. 2019, PAC-Bayes compression at ImageNet scale — [cited in arXiv:2407.06765](https://arxiv.org/pdf/2407.06765)
  - Lotfi et al. 2022 — [arXiv:2211.13609](https://arxiv.org/abs/2211.13609)
  - Lotfi et al. 2023, non-vacuous bounds for LLMs — [arXiv:2312.17173](https://arxiv.org/abs/2312.17173)
- **[Emp]** Adversarial-risk PAC-Bayes certificates with norm ingredients are non-vacuous for MNIST (small net) and CIFAR-10 (deep net) stochastic CNNs. — [Mustafa et al., AISTATS 2024](https://proceedings.mlr.press/v238/mustafa24a/mustafa24a.pdf)

### Inferences
- The honest answer for the report: the tightest *uniform, capacity-type* bounds on real deep nets are still off by one or more orders of magnitude, except for restricted architectures (sparse or nearly linear) or contested data-dependent constructions. Non-vacuity at scale has required giving up uniformity over the architecture class, either by moving to a compressed or stochastic surrogate or by depending on the algorithm.

### Gaps
- I could not extract a specific (bound, test error) pair from Galanti et al. 2023 or Than & Phan 2025 in this session. Their "almost non-vacuous" and "non-vacuous" claims are verified only at the abstract/summary level.
- No norm/Rademacher bound evaluated on a real pretrained transformer LLM was found.

---

## Reference list (arXiv ids verified against the arXiv API in this session unless flagged)
- Allen-Zhu, Li, Song 2018. A Convergence Theory for Deep Learning via Over-Parameterization. arXiv:1811.03962
- Andriushchenko, Croce, Müller, Hein, Flammarion 2023. A Modern Look at the Relationship between Sharpness and Generalization. ICML 2023. arXiv:2302.07011
- Arora, Ge, Neyshabur, Zhang 2018. Stronger generalization bounds for deep nets via a compression approach. ICML 2018. arXiv:1802.05296
- Arora, Du, Hu, Li, Wang 2019. Fine-Grained Analysis of Optimization and Generalization for Overparameterized Two-Layer NNs. ICML 2019. arXiv:1901.08584
- Bartlett, Foster, Telgarsky 2017. Spectrally-normalized margin bounds for neural networks. NeurIPS 2017. arXiv:1706.08498
- Bartlett, Harvey, Liaw, Mehrabian 2017/2019. Nearly-tight VC-dimension and pseudodimension bounds for piecewise linear NNs. JMLR 2019. arXiv:1703.02930
- Bartlett, Long, Lugosi, Tsigler 2020. Benign Overfitting in Linear Regression. PNAS. arXiv:1906.11300
- Bartlett, Montanari, Rakhlin 2021. Deep learning: a statistical viewpoint. Acta Numerica 30:87–201. arXiv:2103.09177; DOI:10.1017/S0962492921000027
- Bazinet, Zantedeschi, Germain 2026. Bound to Disagree: Generalization Bounds via Certifiable Surrogates. arXiv:2602.23128
- Belkin 2021. Fit without fear. arXiv:2105.14368
- Belkin, Hsu, Ma, Mandal 2019. Reconciling modern ML practice and the bias-variance trade-off. PNAS. arXiv:1812.11118; DOI:10.1073/pnas.1903070116
- Cao, Gu 2019. Generalization Bounds of SGD for Wide and Deep Neural Networks. NeurIPS 2019. arXiv:1905.13210
- Dziugaite, Roy 2017. Computing Nonvacuous Generalization Bounds for Deep (Stochastic) NNs. arXiv:1703.11008 (cross-ref)
- Dziugaite, Drouin, et al. 2020. In Search of Robust Measures of Generalization. NeurIPS 2020. arXiv:2010.11924
- Edelman, Goel, Kakade, Zhang 2021/2022. Inductive Biases and Variable Creation in Self-Attention Mechanisms. ICML 2022. arXiv:2110.10090
- Frei, Chatterji, Bartlett 2022. Benign Overfitting without Linearity. COLT 2022. arXiv:2202.05928
- Frei, Vardi 2025. Trained Transformer Classifiers Generalize and Exhibit Benign Overfitting In-Context. ICLR 2025 (arXiv id not verified)
- Galanti, Xu, Galanti, Poggio 2023. Norm-based Generalization Bounds for Sparse Neural Networks. NeurIPS 2023. arXiv:2301.12033 (id confirmed via arXiv abstract page in search)
- Gastpar, Nachum, Shafer, Weinberger 2023. Fantastic Generalization Measures are Nowhere to be Found. arXiv:2309.13658 (venue ICLR 2024 unverified)
- Golikov 2024. A Generalization Bound for Nearly-Linear Networks. arXiv:2407.06765
- Golowich, Rakhlin, Shamir 2017/2020. Size-Independent Sample Complexity of Neural Networks. COLT 2018; Inf. Inference 9(2):473–504. arXiv:1712.06541
- Hastie, Montanari, Rosset, Tibshirani 2019/2022. Surprises in High-Dimensional Ridgeless Least Squares Interpolation. arXiv:1903.08560
- Henry, Rizvi-Martel, Hahn 2026. Quantitative Generalization Bounds for Multi-Layer Transformers. arXiv:2610.35715
- Hsu, Ji, Telgarsky, Wang 2021. Generalization bounds via distillation. ICLR 2021. arXiv:2104.05641
- Jacot, Gabriel, Hongler 2018. Neural Tangent Kernel. NeurIPS 2018. arXiv:1806.07572
- Jiang, Neyshabur, Mobahi, Krishnan, Bengio 2019/2020. Fantastic Generalization Measures and Where to Find Them. ICLR 2020. arXiv:1912.02178
- Jiang, Huang, Zhang, Suzuki 2024. Unveil Benign Overfitting for Transformer in Vision. arXiv:2409.19345
- Joshi, Vardi, Srebro 2023. Noisy Interpolation Learning with Shallow Univariate ReLU Networks. arXiv:2307.15396
- Koehler, Zhou, Sutherland, Srebro 2021. Uniform Convergence of Interpolators. NeurIPS 2021. arXiv:2106.09276
- Kornowski, Yehudai, Shamir 2023. From Tempered to Benign Overfitting in ReLU NNs. arXiv:2305.15141
- Ledent, Mustafa, Lei, Kloft 2019/2021. Norm-based generalisation bounds for multi-class CNNs. arXiv:1905.12430
- Li, Hu, Lian, Tian, et al. 2026. Sharper Generalization Bounds for Transformer. arXiv:2603.21541
- Long, Sedghi 2019/2020. Generalization bounds for deep convolutional neural networks. ICLR 2020. arXiv:1905.12600
- Lotfi et al. 2022. PAC-Bayes Compression Bounds So Tight That They Can Explain Generalization. arXiv:2211.13609 (cross-ref)
- Lotfi et al. 2023. Non-Vacuous Generalization Bounds for Large Language Models. arXiv:2312.17173 (cross-ref)
- Magen et al. 2024. Benign Overfitting in Single-Head Attention. arXiv:2410.07746
- Mallinar et al. 2022. Benign, Tempered, or Catastrophic: A Taxonomy of Overfitting. NeurIPS 2022. arXiv:2207.06569
- Mei, Montanari 2019. Random features regression: precise asymptotics and double descent. arXiv:1908.05355
- Mousavi-Hosseini, Sanford, Wu, Erdogdu 2025. When Do Transformers Outperform Feedforward and Recurrent Networks? arXiv:2503.11272
- Mustafa et al. 2024. Non-vacuous Generalization Bounds for Adversarial Risk in Stochastic NNs. AISTATS 2024 (PMLR v238)
- Muthukumar et al. 2019. Harmless interpolation of noisy data in regression. arXiv:1903.09139
- Nagarajan, Kolter 2019. Uniform convergence may be unable to explain generalization in deep learning. NeurIPS 2019. arXiv:1902.04742
- Nagarajan, Kolter 2019. Deterministic PAC-Bayesian bounds via generalizing noise-resilience. arXiv:1905.13344
- Nakkiran et al. 2019. Deep Double Descent. arXiv:1912.02292
- Negrea, Dziugaite, Roy 2019/2020. In Defense of Uniform Convergence. ICML 2020. arXiv:1912.04265
- Neyshabur, Tomioka, Srebro 2015. Norm-Based Capacity Control in Neural Networks. COLT 2015. arXiv:1503.00036
- Neyshabur, Bhojanapalli, McAllester, Srebro 2017. Exploring Generalization in Deep Learning. NeurIPS 2017. arXiv:1706.08947
- Neyshabur, Bhojanapalli, Srebro 2017/2018. A PAC-Bayesian Approach to Spectrally-Normalized Margin Bounds. ICLR 2018. arXiv:1707.09564
- Neyshabur, Li, Bhojanapalli, LeCun, Srebro 2018. Towards Understanding the Role of Over-Parametrization. ICLR 2019. arXiv:1805.12076
- Pinto, Rangamani, Poggio 2024. On Generalization Bounds for Neural Networks with Low Rank Layers. arXiv:2411.13733
- Rouchouse, Gonon, Gribonval, Guedj 2025. Non-Vacuous Generalization Bounds: Can Rescaling Invariances Help? arXiv:2509.26149
- Sakai, Imaizumi 2026. Spectrum-Adaptive Generalization Bounds for Trained Deep Transformers. arXiv:2605.07297
- Sterkenburg, Herrmann, Romeijn 2026. Benign interpolation and Occam's razor. arXiv:2608.03386
- Suzuki, Abe, Nishimura 2019/2020. Compression based bound for non-compressed network. ICLR 2020. arXiv:1909.11274 (authors not re-verified)
- Than, Phan 2025. Non-vacuous Generalization Bounds for DNNs without any modification to the trained models. arXiv:2503.07325
- Trauger, Tewari 2023/2024. Sequence Length Independent Norm-Based Generalization Bounds for Transformers. AISTATS 2024. arXiv:2310.13088
- Truong 2024. On Generalisation Error Bounds for Transformers. arXiv:2410.11500
- Vardi 2022. On the Implicit Bias in Deep-Learning Algorithms. arXiv:2208.12591
- Wei, Ma 2019. Data-dependent Sample Complexity of Deep NNs via Lipschitz Augmentation. NeurIPS 2019. arXiv:1905.03684
- Zhang, Bengio, Hardt, Recht, Vinyals 2017/2021. Understanding deep learning (still) requires rethinking generalization. ICLR 2017 arXiv:1611.03530; CACM 64(3):107–115, DOI:10.1145/3446776
- Zhang, Ding, Fu, Zhang 2026. Benign Overfitting in Adversarial Training for Vision Transformers. arXiv:2604.19724
- Zhou, Sutherland, Srebro 2020. On Uniform Convergence and Low-Norm Interpolation Learning. NeurIPS 2020. arXiv:2006.05942
