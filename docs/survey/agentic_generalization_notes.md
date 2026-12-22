# Agentic generalization: generalization bounds, sample complexity and statistical guarantees for sequential decision-making and LLM agents

Scope note for the report writer. These notes cover RL/sequential-decision theory, imitation learning and error compounding, LLM-agent/test-time-compute/RL-fine-tuning theory (2023–2026), and statistical (conformal/PAC) safety certificates for agents. Each item is labelled **[T]** = proven theorem (as stated by the authors), **[E]** = empirically evaluated bound or certificate value, **[H]** = heuristic/conjecture/survey claim. Items marked **(unverified)** were recalled from background knowledge and were *not* re-checked against the primary source in this session; treat their exact constants/exponents as provisional. Metadata (title, authors, date, arXiv id) for every arXiv id listed in the reference section was retrieved from the arXiv API in this session unless flagged.

---

## Q1. RL generalization theory foundations (PAC-MDP, function approximation, DEC, offline RL, cross-environment generalization, PAC-Bayes for control, multi-agent)

### Takeaway
Classical RL theory now has a near-complete *statistical* characterisation of online interactive learning (the Decision-Estimation Coefficient is necessary and sufficient), and offline RL has a settled "pessimism + single-policy concentrability" paradigm; but these are worst-case sample-complexity/regret statements over structured function classes, essentially never numerically evaluated on deep RL systems. The only family that produces *numerical, non-vacuous* certificates for learned (neural) policies in new environments is PAC-Bayes control (Majumdar and collaborators), at small-robot scale.

### Cited Findings

**Tabular / PAC-MDP baseline**
- **[T] (unverified)** Kakade (2003, PhD thesis, UCL) formalised sample complexity of exploration for PAC-MDP algorithms; Azar, Munos & Kappen (2013, *Machine Learning* 91:325–349) proved minimax-optimal sample complexity with a generative model of order $\tilde O\!\big(\tfrac{|S||A|}{(1-\gamma)^3\varepsilon^2}\big)$ for $\varepsilon$-optimal Q-values. These are the standard "tabular" yardsticks; I did not re-fetch these sources this session.

**General function approximation (online)**
- **[T]** Jiang, Krishnamurthy, Agarwal, Langford & Schapire (ICML 2017, arXiv:1610.09512), "Contextual Decision Processes with Low Bellman Rank are PAC-Learnable": the Bellman rank $M$ (rank of the average Bellman-error matrix) gives PAC learnability with sample complexity polynomial in $M$, number of actions $K$, horizon $H$, $1/\varepsilon$ and $\log|\mathcal F|$, independent of the number of observations — [arXiv](https://arxiv.org/abs/1610.09512). (Exact polynomial not re-checked.)
- **[T]** Jin, Liu & Miryoosefi (NeurIPS 2021, arXiv:2102.00815), "Bellman Eluder Dimension: New Rich Classes of RL Problems, and Sample-Efficient Algorithms": BE dimension subsumes low Bellman rank and low eluder dimension; the GOLF algorithm attains regret of the form $\tilde O\big(H\sqrt{d_{\mathrm{BE}}\,K\log\mathcal N(\mathcal F)}\big)$ over $K$ episodes — [arXiv](https://arxiv.org/abs/2102.00815). (Regret form from memory; unverified.)
- **[T]** Foster, Kakade, Qian & Rakhlin (2021, arXiv:2112.13487), "The Statistical Complexity of Interactive Decision Making": the abstract says the Decision-Estimation Coefficient (DEC) is "proven to be both necessary and sufficient for sample-efficient interactive learning." They give (1) a lower bound on optimal regret for any interactive decision-making problem in terms of the DEC, and (2) the Estimation-to-Decisions (E2D) meta-algorithm, whose regret matches the lower bound up to the estimation term. Applied to RL, the DEC "recovers essentially all existing hardness results and lower bounds" — [arXiv](https://arxiv.org/abs/2112.13487). Schematically **(form recalled, unverified constants)**: $\mathrm{Reg}(T)\lesssim\min_{\gamma>0}\{\mathrm{dec}_\gamma(\mathcal M)\,T+\gamma\,\mathrm{Est}(T)\}$ with $\mathrm{Est}(T)\approx\log|\mathcal M|$, and a matching lower bound $\mathrm{Reg}(T)\gtrsim \mathrm{dec}_{\gamma}(\mathcal M)\,T$ at an appropriate $\gamma\asymp\sqrt{T}$-scale.

**Offline RL: concentrability and pessimism**
- **[T]** Jin, Yang & Wang (ICML 2021, arXiv:2012.15085), "Is Pessimism Provably Efficient for Offline RL?": pessimistic value iteration (PEVI) with an uncertainty penalty $\Gamma_h$ has suboptimality bounded by the "intrinsic uncertainty" $\mathrm{SubOpt}(\hat\pi)\le 2\sum_h\mathbb E_{\pi^*}[\Gamma_h(s_h,a_h)]$, i.e., only the coverage of the *optimal* policy's distribution matters; specialised to linear MDPs it gives a $\sqrt{\cdot/N}$-type rate in feature dimension $d$ and horizon $H$ — [arXiv](https://arxiv.org/abs/2012.15085). (Form from memory; the exact linear-MDP constant was not re-checked.)
- **[T]** Xie, Cheng, Jiang, Mineiro & Agarwal (NeurIPS 2021, arXiv:2106.06926), "Bellman-consistent Pessimism for Offline Reinforcement Learning": pessimism over the version space of Bellman-consistent value functions with general function approximation; competes with any comparator policy $\pi$ covered by the data with an $O(\sqrt{C_\pi/n})$-type rate in a single-policy concentrability coefficient $C_\pi$ — [arXiv](https://arxiv.org/abs/2106.06926). (Rate recalled, unverified.)

**Generalization across environments / contexts**
- **[T]** Ghosh, Rahme, Kumar, Zhang, Adams & Levine (NeurIPS 2021, arXiv:2107.06277), "Why Generalization in RL is Difficult: Epistemic POMDPs and Implicit Partial Observability": generalisation to unseen test-time MDPs from a limited training set turns a fully observed MDP into an "epistemic POMDP"; Bayes-optimal test-time behaviour may require adaptive/stochastic policies, and deterministic Markov policies that are optimal on training environments can be arbitrarily suboptimal at test time — [arXiv](https://arxiv.org/abs/2107.06277). (Paper verified; statement paraphrased from memory.)
- **[H]** Kirk, Zhang, Grefenstette & Rocktäschel (JAIR 2023, arXiv:2111.09794), "A Survey of Zero-shot Generalisation in Deep Reinforcement Learning": the reference survey for the contextual-MDP formalism of zero-shot generalisation; it is primarily a taxonomy/benchmark survey rather than a source of bounds — [arXiv](https://arxiv.org/abs/2111.09794).

**PAC-Bayes for robot control (the main source of non-vacuous numbers)**
- **[T]** Majumdar, Farid & Sonar (IJRR 2021, arXiv:1806.04225; DOI 10.1177/0278364920959444), "PAC-Bayes Control": they reduce generalisation to new environments to supervised generalisation. Environments $E\sim\mathcal D$ are drawn i.i.d., costs lie in $[0,1]$, and the prior $P_0$ over policies is chosen independently of the $N$ training environments. Under these assumptions a McAllester/Maurer-type bound holds w.p. $\ge 1-\delta$ for every posterior $P$: $C_{\mathcal D}(P)\le C_S(P)+\sqrt{\tfrac{\mathrm{KL}(P\|P_0)+\log(2\sqrt N/\delta)}{2N}}$ (also a tighter kl-inverse version). The bound is optimised directly, by relative-entropy programming for finite policy spaces and by SGD for NN policies — [arXiv](https://arxiv.org/abs/1806.04225). (Exact bound form from memory.)
- **[E]** Reported values from the same paper: in obstacle avoidance with 100 training environments, "the PAC-Bayes policy is guaranteed (with probability 1-δ=0.99) to have an expected success rate of 82.2%", against a true success rate of about 91.3% estimated from $10^5$ environments — [arXiv HTML](https://arxiv.org/html/1806.04225.pdf). For neural-network grasping the guaranteed success on novel objects is 70.6%, with an empirical test success of ≈82.0% — [arXiv PDF](https://arxiv.org/pdf/1806.04225). On Parrot Swing drone hardware, the empirical success rate in unseen real environments was ≈90% (18/20 trials) — [arXiv PDF](https://arxiv.org/pdf/1806.04225). A secondary summary gives the hardware guarantee as 88.6% — [Lacuna summary](https://lacuna.tiptreesystems.com/work/pac-bayes-control-learning-policies-that-provably-generalize-to-novel/wrk_5e123d57a1d427216bad20cf66c29428). I did not confirm the 88.6% figure in the primary text. With distributionally robust bounds and 5,000 training environments the guarantee is 80.3%, against ≈91.8% true — [IJRR](https://journals.sagepub.com/doi/full/10.1177/0278364920959444).
- **[E]** Veer & Majumdar (CoRL 2020, PMLR v155; arXiv:2002.12852), "Probably Approximately Correct Vision-Based Planning using Motion Primitives". They use an ES-trained prior followed by convex PAC-Bayes optimisation for a UAV and a quadruped with vision, and "obtained PAC-Bayes bounds that guarantee successful traversal of 75−80% of the environments on average" — [PMLR](https://proceedings.mlr.press/v155/veer21a/veer21a.pdf).
- **[E]** arXiv:2111.08733 ("Learning Provably Robust Motion Planners Using Funnel Libraries", Majumdar group). Its UAV PAC-Bayes bound is 19.7% failure (≥80.3% success), against an estimated true cost of 15.7%. Its ego-vehicle bound is 16.23% failure (≥83.77% success) — [arXiv](https://arxiv.org/pdf/2111.08733).
- **[E]/[H]** arXiv:2202.05894 ("Failure Prediction with Statistical Guarantees for Vision-Based Robot Control"; Farid, Snyder, Ren, Majumdar, RSS 2022 — authors/venue unverified) trains PAC-Bayes-certified failure predictors. It notes as a limitation the difficulty of "developing meaningful guarantees in settings where the policy has a significantly higher (e.g., 99.9%) success rate" — [arXiv](https://arxiv.org/pdf/2202.05894).

**Multi-agent**
- **[T?]** Mahajan et al. (arXiv:2202.00104, "Generalization in Cooperative Multi-Agent Systems") study "combinatorial generalisation" to changing agent numbers and capabilities. The abstract notes that prior works "provide no performance guarantees"; I did not retrieve the paper's own theorem statements — [arXiv](https://arxiv.org/abs/2202.00104).
- **[H]** An agentic-RL survey (arXiv:2509.02547) asserts that joint MARL "sample complexity grows roughly linearly with the number of agents and quadratically with interaction depth" — [arXiv](https://arxiv.org/html/2509.02547v5). This reads as an unsupported heuristic; I found no theorem behind it.

### Inferences
- The DEC and Bellman-eluder results are *learnability* theory (rates in $T$, $H$, dimension). They are the right analogue of VC/Rademacher theory for interactive learning, but nobody evaluates them numerically on deep or LLM policies; the complexity measures cannot be computed for transformer policy classes.
- PAC-Bayes control is the closest analogue of the "non-vacuous PAC-Bayes bounds for deep nets" programme in supervised learning. It works because the *unit of sampling is an environment*, costs are bounded, and the posterior stays close to a data-independent (or held-out-trained) prior. Gaps between bound and truth of roughly 8–15 points are typical at $N$ = 100–5,000 environments.

### Gaps
- I did not verify the exact constants and exponents of Azar et al. (2013), Bellman rank, BE-dimension regret, Jin-Yang-Wang or Xie et al. against the primary PDFs. The rates listed are standard but provisional.
- I found no PAC-Bayes or other numerical generalization certificate for an RL-fine-tuned LLM agent across environments.
- Multi-agent generalization bounds (e.g., PAC bounds for learning equilibria from samples, or Markov-game sample complexity) were not surveyed in depth.

---

## Q2. Imitation learning, behaviour cloning, compounding error, and autoregressive LLMs as imitation

### Takeaway
The folklore "$O(\varepsilon T^2)$ for behaviour cloning vs $O(\varepsilon T)$ for DAgger" has been substantially revised. With the log-loss and a Hellinger-distance analysis, offline BC is horizon-independent for sparse rewards and linear in $H$ for dense rewards (Foster–Block–Misra 2024). The error amplification seen in practice is now attributed theoretically to misspecification, with an $\Omega(H)$ barrier for any next-token-prediction-style objective (Rohatgi et al. 2025). A parallel 2025–2026 PAC theory of autoregressive chain-of-thought (CoT) learners shows that CoT supervision makes sample complexity independent of generation length $T$, whereas end-to-end supervision can incur any rate between constant and linear in $T$.

### Cited Findings
- **[T]** Ross & Bagnell (AISTATS 2010): if the deterministic expert's per-step error is $\varepsilon$ under the expert distribution, BC gives $J(\pi^*)-J(\hat\pi)\lesssim\min\{H,\varepsilon H^2\}$. Rajaraman et al. restate this and give the intuition that "the probability of making the first error at time t is $\epsilon(1-\epsilon)^{t-1}$" — [arXiv:2009.05990](https://arxiv.org/pdf/2009.05990). A 2021 paper confirms that the BC $H^2$ reduction "is not improvable for BC" — [arXiv:2102.12948](https://arxiv.org/pdf/2102.12948).
- **[T]** Ross, Gordon & Bagnell (AISTATS 2011, arXiv:1011.0686), DAgger: reducing IL to no-regret online learning gives performance $J(\hat\pi)\le J(\pi^*)+uT\varepsilon_N+O(1)$, where $u$ is a recoverability constant. The improvement to linear-in-$T$ depends on recoverability; when $u=O(T)$ "one mistake can derail the entire trajectory" and the bound degrades to $O(T^2\varepsilon)$ — [UMass lecture notes summarising Ross et al.](https://people.cs.umass.edu/~sniekum/classes/LFH-S2/lectures/limitbc.pdf); [arXiv:1011.0686](https://arxiv.org/abs/1011.0686).
- **[T]** Rajaraman, Yang, Jiao & Ramachandran (NeurIPS 2020, arXiv:2009.05990), "Toward the Fundamental Limits of Imitation Learning". In the tabular setting, mimicking the expert wherever possible is "$\lesssim \frac{|\mathcal{S}| H^2 \log (N)}{N}$ suboptimal", and a lower bound "$\gtrsim |\mathcal{S}| H^2 / N$" holds even when the learner may actively query the expert. Consequently, DAgger-like interactive algorithms "cannot improve over behavior cloning in the worst case" — [arXiv](https://arxiv.org/abs/2009.05990).
- **[T]** Foster, Block & Misra (NeurIPS 2024, arXiv:2407.15007), "Is Behavior Cloning All You Need? Understanding Horizon in Imitation Learning". Log-loss BC "achieve[s] horizon-independent sample complexity in offline IL whenever (i) the range of the cumulative payoffs is controlled, and (ii) an appropriate notion of supervised learning complexity for the policy class is controlled" — [arXiv](https://arxiv.org/abs/2407.15007).
  - Key steps. The trajectory-level MLE satisfies $D^2_{\mathrm H}(\mathbb P^{\pi^*},\mathbb P^{\hat\pi})\le 12\,\log(|\Pi|/\delta)/n$, horizon-free (Prop. B.1 as restated by a 2026 follow-up) — [arXiv:2606.30923](https://arxiv.org/pdf/2606.30923). A regret decomposition in squared Hellinger distance then yields $J(\pi^*)-J(\hat\pi)\lesssim R\cdot\log(|\Pi|\delta^{-1})/n$ for deterministic experts, where $R$ is the range of the cumulative reward — [arXiv PDF](https://arxiv.org/pdf/2407.15007). This is horizon-independent for sparse rewards ($R=O(1)$) and linear for dense rewards ($R=H$).
  - For stochastic experts the bound is of order $H\sqrt{\log|\Pi|/n}$ (variance-dependent), as summarised by a 2026 follow-up — [arXiv:2603.20538](https://arxiv.org/html/2603.20538). The authors also show "online IL cannot improve over offline IL with the logarithmic loss, even in benign MDPs" without further assumptions on the policy class.
  - Assumptions: realizability ($\pi^*\in\Pi$), finite or covered class, and stationary policies for the $H$-independence of $\log|\Pi|$. The approximation-error term is *not* horizon-independent.
  - Experiments: standard RL tasks and autoregressive language generation; no numerical bound values are reported as certificates.
- **[T]** Rohatgi, Block, Huang, Krishnamurthy & Foster (2025, arXiv:2502.12465), "Computational-Statistical Tradeoffs at the Next-Token Prediction Barrier". Under misspecification, with approximation factor $C\ge1$ relative to the best in class, they show:
  - $C$ "indeed grows with $H$ for next-token prediction";
  - information-theoretically $C=O(1)$ is achievable;
  - robust next-token prediction achieves $C=\tilde O(H)$, but "any next-token prediction-style objective must suffer $C=\Omega(H)$";
  - for autoregressive linear models, no computationally efficient algorithm achieves $C=e^{(\log H)^{1-\Omega(1)}}$.
  
  The results extend to BC — [arXiv](https://arxiv.org/abs/2502.12465).
- **[T]** A 2026 follow-up (arXiv:2605.12316, "Autoregressive Learning in Joint KL: Sharp Oracle Bounds and Lower Bounds") argues the horizon behaviour is *metric-dependent*. In joint-KL (the population objective of log-loss), approximation-error amplification is $\Theta(1)$ and the estimation error is $\Theta(H\log|\Pi|/n)$. In squared Hellinger (Rohatgi et al.), amplification is $\Theta(H)$ — [arXiv](https://arxiv.org/pdf/2605.12316). (Snippet-level verification only.)
- **[T]** Block, Jadbabaie, Pfrommer & Simchowitz (NeurIPS 2023, arXiv:2307.14619), "Provable Guarantees for Generative Behavior Cloning: Bridging Low-Level Stability and High-Level Behavior". Combining low-level incremental stability of the dynamics with a generative (e.g., diffusion) high-level policy and noise-injection/smoothing gives imitation guarantees in continuous control that avoid compounding — [arXiv](https://arxiv.org/abs/2307.14619). (Detailed bound not extracted.) A 2026 paper (arXiv:2603.20538) analyses BC with action quantization and gives a quadratic-in-horizon upper bound under stability and probabilistic smoothness — [arXiv](https://arxiv.org/html/2603.20538).
- **[T]** Bachmann & Nagarajan (ICML 2024, arXiv:2403.06963), "The Pitfalls of Next-Token Prediction", separate two failure modes. One is autoregressive *inference* error compounding. The other is a failure of teacher-forced *training*: on a simple path-star graph task, teacher forcing can fail to learn the correct next-token predictor ("Clever Hans" shortcut) — [arXiv](https://arxiv.org/abs/2403.06963). (Characterisation from memory; paper verified.)
- **[T]** PAC theory of autoregressive chain-of-thought learners:
  - Joshi, Vardi, Block, Goel & Li (COLT 2025, arXiv:2503.07932), "A Theory of Learning with Autoregressive Chain of Thought": iterating a *time-invariant* base generator for $T$ steps; "time invariance allows for sample complexity that is independent of the length of the chain-of-thought" — [arXiv](https://arxiv.org/abs/2503.07932).
  - Hanneke, Mehalel & Moran (2026, arXiv:2604.12013), "Sample Complexity of Autoregressive Reasoning: Chain-of-Thought vs. End-to-End". For end-to-end supervision, "essentially any growth rate r(T) between constant and linear can arise". Under CoT supervision the sample complexity "is independent of T" — [arXiv](https://arxiv.org/abs/2604.12013).
  - Altabaa, Lafferty & Montasser (Nov 2026, arXiv:2611.21597). Bagging of CoT-consistent generators achieves the optimal $O\big((d_{\mathrm{VC}}+\log(1/\delta))/\varepsilon\big)$ for binary tokens, independent of $T$; Graph dimension replaces VC for finite alphabets — [arXiv](https://arxiv.org/abs/2611.21597).
  - Li (2026, arXiv:2607.07423): exact-trace realizable PAC learning of full CoT rollouts needs $O\big((\mathrm{DSdim}(H)+\log(1/\delta))/\varepsilon\big)$ samples, "with no dependence on rollout length", even though "one wrong action makes the whole trace incorrect" — [arXiv](https://arxiv.org/abs/2607.07423).
  - Altabaa, Montasser & Lafferty (2025, arXiv:2505.15927) introduce a "CoT information measure" linking CoT risk to end-to-end risk — [arXiv](https://arxiv.org/abs/2505.15927).
  - Doron-Arad, Mehalel & Mossel (2026, arXiv:2605.06819) give an online mistake-bound analogue — [arXiv](https://arxiv.org/abs/2605.06819).
  - Balcan, Blum, Li & Sharma (2025, arXiv:2505.22650) give a PAC framework for learning step-wise verifiers of natural-language CoT — [arXiv](https://arxiv.org/abs/2505.22650).
- **[E]/[H]** Sinha et al. (ICLR 2026, arXiv:2509.09677), "The Illusion of Diminishing Returns". Under an independent, constant per-step accuracy $p$, where any error is fatal, the horizon at success level $s$ is $H_s(p)=\lceil\ln s/\ln p\rceil$ — [paper note](https://github.com/zhaoyang97/Paper-Notes-en/blob/main/docs/ICLR2026/llm_reasoning/the_illusion_of_diminishing_returns_measuring_long_horizon_execution_in_llms.md). Raising per-step accuracy from 95% to 99% moves 100-step success from 0.6% to 36.6% — [paper note](https://en.papernotes.org/ICLR2026/llm_reasoning/the_illusion_of_diminishing_returns_measuring_long_horizon_execution_in_llms/). Empirically, "the per-step error rate itself rises as the task progresses" (self-conditioning on prior errors), so the independence assumption fails — [summary](https://inquiringlines.com/papers/2509.09677/).

### Inferences
- For LLMs trained by next-token log-loss, the modern theory says compounding error is *not* intrinsic in the realizable case: Hellinger error at the sequence level is horizon-free. Compounding re-enters through (a) misspecification ($\Omega(H)$ for NTP-style objectives in Hellinger), (b) dense per-step losses ($R=H$), and (c) distribution shift at deployment (new tools/environments), which none of these theorems cover.
- The autoregressive-CoT PAC results are the cleanest "generalization bounds for reasoning chains". They are realizable, distribution-free VC/DS-dimension bounds for the *base generator class*, which for transformers would be astronomically large. They are therefore statements about *horizon dependence*, not usable numerical certificates.
- The $p^H$ model is the de facto "union-bound" model of agent failure. Self-conditioning means real agents are worse than independent, so union/independence bounds are optimistic for success, not conservative.

### Gaps
- I did not extract the precise smoothing/action-chunking theorem from Block et al. 2023/2024 (e.g., the "action chunking" or "smoothed online learning" follow-ups).
- I found no paper that evaluates a Foster–Block–Misra-type bound numerically for an LLM.

---

## Q3. LLM-agent-specific theory (2023–2026): test-time search, self-improvement, RL fine-tuning, outcome vs process rewards, coverage, agent regret

### Takeaway
A coherent learning-theoretic programme (Foster, Block, Huang, Rohatgi, Jiang, Xie, Rakhlin et al.) now treats LLM post-training and inference-time compute as RL with a pre-trained policy. The central quantity is **coverage**: the probability mass the base model places on high-quality responses, a concentrability-type coefficient. Its key results are:
- best-of-N is provably non-monotone (reward hacking), and pessimistic rejection sampling fixes this;
- self-improvement equals "sharpening", which is limited by coverage;
- outcome supervision is statistically no harder than process supervision up to poly($H$);
- coverage, unlike cross-entropy, generalises at a rate free of sequence length.

Agent-level theory (e.g., RAFA's $\sqrt T$ regret) mostly works by reduction to classical Bayesian RL under strong idealisations of the LLM as a posterior sampler or planner.

### Cited Findings
- **[T]** Huang, Block, Liu, Jin, Zhang, Krishnamurthy & Foster (2025, arXiv:2503.21878), "Is Best-of-N the Best of Them? Coverage, Scaling, and Optimality in Inference-Time Alignment". Best-of-N "with an ideal choice for N can achieve optimal performance under stringent notions of coverage, but provably suffers from reward hacking when N is large". Their InferenceTimePessimism (rejection sampling implementing pessimism) is proven optimal and "scaling-monotonic", i.e., it does not degrade with $N$ — [arXiv](https://arxiv.org/abs/2503.21878). Assumptions: an imperfect reward model with bounded error under the base policy, with coverage measured by density-ratio-type coefficients between the optimal and base policies.
- **[T]** Huang, Block, Foster, Rohatgi, Zhang, Simchowitz, Ash & Krishnamurthy (ICLR 2025, arXiv:2412.01951), "Self-Improvement in Language Models: The Sharpening Mechanism". Self-improvement is formalised as using the model as its own verifier to "sharpen" mass onto high-quality sequences. The SFT-based approach "is minimax optimal whenever the initial model has sufficient coverage", while RLHF-based self-improvement "can improve over SFT-based self-improvement by leveraging online exploration, bypassing the need for coverage" — [arXiv](https://arxiv.org/abs/2412.01951). Authors beyond the first four are from memory.
- **[T]** Chen, Huang, Golowich, Malladi, et al. (2025, arXiv:2510.15020), "The Coverage Principle: How Pre-Training Enables Post-Training". Coverage "is necessary and sufficient for post-training and test-time scaling methods such as Best-of-N to succeed". Maximum likelihood implicitly optimises coverage, and "coverage generalizes faster than cross-entropy, avoiding spurious dependence on problem-dependent parameters such as the sequence length". Interventions with provable benefits are checkpoint selection, gradient normalisation and test-time decoding — [arXiv](https://arxiv.org/abs/2510.15020).
- **[T]** Foster, Mhammedi & Rohatgi (2025, arXiv:2503.07453), "Is a Good Foundation Necessary for Efficient Reinforcement Learning? The Computational Role of the Base Model". In a sampling-oracle model with linear-softmax policies, coverage "while not necessary for data efficiency, lower bounds the runtime of any algorithm in our framework". They also give inference-time exploration results — [arXiv](https://arxiv.org/abs/2503.07453).
- **[T]** Jia, Rakhlin & Xie (2025, arXiv:2502.10581), "Do We Need to Verify Step by Step? Rethinking Process Supervision from a Theoretical Perspective". "Under standard data coverage assumptions, reinforcement learning through outcome supervision is no more statistically difficult than through process supervision, up to polynomial factors in horizon". The tool is a "Change of Trajectory Measure Lemma". With a verifier or rollout access, "any policy's advantage function can serve as an optimal process reward model". The authors conclude that empirical gaps "likely" stem from algorithmic rather than statistical limits — [arXiv](https://arxiv.org/abs/2502.10581).
- **[T]** Liu, Hu, Zhang, Guo, Ke, Liu & Wang (ICML 2024, PMLR v235; arXiv:2309.17382), "Reason for Future, Act for Now (RAFA)". The LLM is cast as performing in-context Bayesian learning (posterior over the environment from a memory buffer) plus multi-step planning, executing only the first action. They prove "RAFA achieves a √T regret, which makes RAFA the first autonomous LLM agent with provable sample efficiency guarantees" — [ar5iv](https://ar5iv.labs.arxiv.org/html/2309.17382); [PMLR](https://proceedings.mlr.press/v235/liu24ab.html). The guarantee is inherited from an idealised RL counterpart: "RAFA inherits provable sample efficiency guarantees from RL" — [ar5iv](https://ar5iv.labs.arxiv.org/html/2309.17382). It therefore holds only if the LLM's learning and planning subroutines behave as the assumed Bayesian posterior and planner.
- **[T]/[E]** Park, Liu, Ozdaglar & Zhang (arXiv:2403.16843), "Do LLM Agents Have Regret? A Case Study in Online Learning and Games". They study the regret of LLM agents empirically in online learning and repeated games and provide theoretical conditions/explanations for no-regret behaviour — [arXiv](https://arxiv.org/abs/2403.16843). Venue (ICLR 2025?) unverified.
- **[H]** Lin & Xu (2025), as summarised in an agentic-RL survey, claim tool-integrated reasoning "fundamentally expands LLM capabilities beyond the 'invisible leash' of pure-text RL by introducing deterministic tool-driven state transitions" — [survey arXiv:2509.02547](https://arxiv.org/html/2509.02547v5). This is a support/expressivity argument, not a generalization bound; I did not verify the primary source.

### Inferences
- The modern LLM-RL theory deliberately replaces "generalization bound over a hypothesis class" with **coverage/concentrability of the base model**, inherited from offline RL (Q1). The unifying statement is roughly: post-training or search can only reliably reach behaviour that the base policy already covers with non-negligible mass; exploration (online RL) can bypass this statistically but not computationally (Foster–Mhammedi–Rohatgi).
- These are proven theorems in stylised models: finite or log-covered policy classes, realizability, bounded-error reward models, a single-prompt or contextual-bandit view of responses. None evaluates a numeric bound on a production LLM.
- For *agents* (multi-turn, tool use), the horizon reappears through trajectory-level coverage. Jia–Rakhlin–Xie's poly($H$) and Foster–Block–Misra's $R$-dependence are the best available guidance on how outcome-reward RL fine-tuning of agents should scale with episode length.

### Gaps
- I found no PAC or sample-complexity theorem specifically for *generalisation of an agent to new tools/APIs or new environments* (as opposed to new prompts from the same distribution).
- I did not locate a theory of verifier-guided tree search (beam/MCTS with PRMs) beyond best-of-N and rejection sampling; there may be 2025–2026 work I did not retrieve.
- I did not verify the full author lists of 2503.21878, 2412.01951 and 2510.15020 beyond the first four authors returned by arXiv.

---

## Q4. Statistical safety guarantees for agents (conformal prediction, risk control, PAC monitoring) and compounding of failure across steps

### Takeaway
The *only* finite-sample, distribution-free guarantees that are actually instantiated for LLM-based planners and agents today are conformal prediction / risk-control certificates, starting with KnowNo (Ren et al., CoRL 2023). They hold by construction, marginally, under exchangeability of calibration and test episodes. They do not bound generalization of a learned model class, and their cost is paid in help or abstention rate (often very high). Multi-step validity is obtained either by sequence-level calibration (KnowNo) or by union/compositional bounds across stages. 2025–2026 work extends this to cost-aware agent orchestration, adaptive stopping of multi-turn agents, early-abort cascades and continuous agent evaluation under drift.

### Cited Findings
- **[T]** Split conformal: for exchangeable calibration and test data, $\mathbb P\big(y_{\text{test}}\in C(x_{\text{test}})\big)\ge 1-\varepsilon$, marginally over the calibration draw. **[T]** Conformal risk control (Angelopoulos, Bates, Fisch, Lei & Schuster, ICLR 2024, arXiv:2208.02814) gives $\mathbb E[L(\hat\lambda)]\le\alpha$ for monotone bounded losses — [PASC references](https://arxiv.org/pdf/2605.18812). **[T]** Learn-then-Test (Angelopoulos, Bates, Candès, Jordan & Lei, arXiv:2110.01052; *Annals of Applied Statistics* 19(2):1641–1662, 2025, DOI 10.1214/24-AOAS1998) gives high-probability risk control $\mathbb P\big(R(\hat\lambda)\le\alpha\big)\ge 1-\delta$ via multiple hypothesis testing over a parameter grid, for arbitrary (non-monotone) risks — [PASC reference list](https://arxiv.org/pdf/2605.18812); [arXiv](https://arxiv.org/abs/2110.01052).
- **[T]+[E]** Ren, Dixit, Bodrova, Singh, et al. (CoRL 2023, PMLR v229; arXiv:2307.01928), "Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners (KnowNo)". They build conformal prediction sets over LLM-proposed multiple-choice next actions and ask a human for help when the set is not a singleton. Their "novel multi-step extension to CP" guarantees "correctness for the entire planning horizon by performing sequence-level calibration in settings where the robot's actions influence the distribution of future inputs" — [PMLR](https://proceedings.mlr.press/v229/ren23a/ren23a.pdf).
  - The guarantee "makes no assumption about the LLM confidences (e.g., calibrated or accurate)"; a weaker LLM is compensated by "triggering more human intervention" — [PMLR](https://proceedings.mlr.press/v229/ren23a/ren23a.pdf).
  - Typical target $1-\varepsilon=85\%$. An over-conservative baseline at $\varepsilon=0.25$ "requires a step-wise help rate of 87%" — [PMLR](https://proceedings.mlr.press/v229/ren23a/ren23a.pdf).
  - A later secondary summary says KnowNo reaches 85% task success while cutting human help by 10–24% — [ACL 2025 paper](https://aclanthology.org/2025.acl-long.958.pdf).
- **[E]** Follow-ups:
  - Wang et al. (HERACLEs, arXiv:2309.10092, "Conformal Temporal Logic Planning using Large Language Models") report that with Llama 2-13b, KnowNo's help rates at $1-\alpha=0.9$ and $0.95$ are 81% and 87%, much higher than HERACLEs' symbolic-decomposition approach — [arXiv](https://arxiv.org/pdf/2309.10092).
  - Liang et al. (NeurIPS 2024, arXiv:2402.06529, "Introspective Planning") compare with KnowNo at an 85% conformal target — [arXiv](https://arxiv.org/pdf/2402.06529).
  - LBAP (arXiv:2403.13198) uses Bayesian inference to improve the success/help trade-off — [arXiv](https://arxiv.org/pdf/2403.13198).
- **[T]/[E]** 2025–2026 agentic extensions:
  - Conformal Constrained Policy Optimization (arXiv:2511.11828, Si et al.): an orchestration policy over LLMs and tools minimises cost subject to conformal reliability. Online conformal prediction "guarantee[s] that Cπ,κ will asymptotically achieve the desired 1 −α coverage" (asymptotic, assuming the policy converges) — [arXiv](https://arxiv.org/pdf/2511.11828).
  - Adaptive Stopping for Multi-Turn LLM Reasoning (arXiv:2604.01413): argues existing LLM-CP methods "only apply to a single model output and cannot handle multi-turn pipelines" and builds CP-based stopping rules for RAG/ReAct agents — [arXiv](https://arxiv.org/abs/2604.01413).
  - Early abort of LLM agent episodes (arXiv:2607.06503): distribution-free calibrated failure detectors per round with jointly optimised recall budgets, "frozen and certified on independent data", ensure successful episodes survive at a user-specified global recall — [arXiv](https://arxiv.org/abs/2607.06503).
  - Gao, Wang & Yu (arXiv:2605.19779), continuous AI-agent evaluation: split conformal and adaptive conformal inference (ACI) give calibration error below 0.02, with ACI widening intervals by 35% after agent releases. They also give compositional uncertainty bounds for multi-agent pipelines (validated only by simulation). Per-agent conditional coverage over 50 agents averaged 80.4%, with 90% of agents within [72%, 90%] — [arXiv](https://arxiv.org/abs/2605.19779).
  - Mehta (arXiv:2602.11619): behavioural consistency across repeated agent runs as a black-box uncertainty signal. On 200 HotpotQA questions × 4 models (8,000 runs), selective prediction reaches 87–88% accuracy at 54–62% coverage, matching a split-conformal baseline — [arXiv](https://arxiv.org/abs/2602.11619).
  - SafePath (arXiv:2505.09427) applies conformal prediction to LLM-based autonomous navigation — [arXiv](https://arxiv.org/abs/2505.09427).
- **[T]** Multi-step factuality: Mohri & Hashimoto (2024) "pioneered conformal factuality". Rubin-Toles et al. (2025) "extend[] this to multi-step reasoning via Approximate Deducibility Graphs", but the method "relies on hand-crafted scoring that leads to overly conservative filtering" — [arXiv:2604.20098](https://arxiv.org/html/2604.20098).
- **[T]** Compounding across steps. The generic certificate for a $T$-step pipeline with per-step miscoverage $\varepsilon_t$ is the union bound $\mathbb P(\text{any step fails})\le\sum_t\varepsilon_t$, so per-step levels must be roughly $\varepsilon/T$. Sequence-level calibration (KnowNo) avoids this by calibrating a single score per episode, at the cost of needing whole-episode calibration data. **(Standard argument; not tied to one source.)**
- **[H]** A limitation for statistical approaches in general: meaningful guarantees are hard when the system already succeeds 99.9% of the time — [arXiv:2202.05894](https://arxiv.org/pdf/2202.05894). The sample size needed to certify a failure rate $\varepsilon$ scales as roughly $1/\varepsilon$.

### Inferences
- Conformal/LTT certificates are the practical state of the art for agents because they are model-agnostic and need only i.i.d./exchangeable episodes. They are *validation-set guarantees*, not generalization bounds in the learning-theory sense, and they break exactly where agents are most exposed: adaptivity, feedback loops, non-exchangeable task streams and adversarial inputs (prompt injection). Online/adaptive conformal methods trade finite-sample marginal validity for long-run average coverage under drift.
- High help rates (81–87% in reported LLM-planner comparisons) show that the price of a guarantee for a weak base model is pushed onto human oversight. Coverage guarantees remain valid but may be operationally vacuous.

### Gaps
- I did not retrieve PAC-style *runtime monitoring* results for LLM agents (e.g., Clopper–Pearson/sequential-testing certificates of failure probability in deployment) beyond the conformal works above.
- I found no conformal guarantee that holds under adversarial manipulation of agent inputs.

---

## Q5. Honest state of the art: are there non-vacuous generalization bounds for deployed LLM agents, and where does theory stop?

### Takeaway
I found **no non-vacuous generalization bound, in the PAC/PAC-Bayes/uniform-convergence sense, for any deployed LLM agent.** What exists:
1. Numerically non-vacuous PAC-Bayes certificates for small neural robot policies over i.i.d. environment distributions (guaranteed success roughly 70–83% vs true 82–92%).
2. Finite-sample conformal/LTT task-success or risk certificates wrapped around black-box LLM planners (target 85–95%, with large help/abstention cost).
3. A rich body of 2024–2026 theorems on horizon dependence, coverage and outcome-vs-process supervision in stylised, realizable models, none numerically instantiated for production systems.

### Cited Findings
- **[E]** The best numerical generalization certificates for learned policies in novel environments are PAC-Bayes control results: 82.2% guaranteed vs ≈91.3% true (obstacle avoidance, $N=100$); 70.6% guaranteed vs ≈82% empirical (NN grasping) — [arXiv:1806.04225](https://arxiv.org/pdf/1806.04225). Vision-based planning achieves 75–80% guaranteed traversal — [PMLR](https://proceedings.mlr.press/v155/veer21a/veer21a.pdf).
- **[E]** For LLM planners the certificates are conformal: KnowNo "achieves target task success rate consistently" thanks to the CP coverage guarantee — [PMLR](https://proceedings.mlr.press/v229/ren23a/ren23a.pdf). Help rates can be very high, e.g., 81%/87% at 90%/95% targets with Llama 2-13b — [arXiv:2309.10092](https://arxiv.org/pdf/2309.10092).
- **[T]** Theory's limits as stated by the theory papers themselves:
  - Foster–Block–Misra's horizon-independence needs realizability, and "the dependence on εapx is not horizon-independent" — [arXiv PDF](https://arxiv.org/pdf/2407.15007).
  - Under misspecification any NTP-style objective has $\Omega(H)$ amplification — [arXiv:2502.12465](https://arxiv.org/abs/2502.12465).
  - Coverage lower-bounds runtime — [arXiv:2503.07453](https://arxiv.org/abs/2503.07453).
  - BoN degrades from reward hacking for large $N$ — [arXiv:2503.21878](https://arxiv.org/abs/2503.21878).
- **[E]** Empirical evidence that independence/union-bound models of multi-step failure are optimistic: per-step error rises with the number of prior errors in context (self-conditioning) — [summary of arXiv:2509.09677](https://inquiringlines.com/papers/2509.09677/).
- **[E]** The online conformal agent-orchestration guarantee is only asymptotic, assuming the policy converges — [arXiv:2511.11828](https://arxiv.org/pdf/2511.11828). Continuous agent-evaluation coverage holds on average with dispersion across agents (72–90%) — [arXiv:2605.19779](https://arxiv.org/abs/2605.19779).

### Inferences
Where theory stops (synthesis):
1. **Non-stationarity and environment shift.** Every guarantee above assumes i.i.d. or exchangeable tasks/environments (PAC-Bayes control, conformal) or a fixed MDP/prompt distribution (RL/IL theorems). New tools, websites and APIs are a distribution shift the bounds do not cover; adaptive conformal methods give only long-run average coverage.
2. **Adaptivity and feedback loops.** Agents' actions change future inputs. KnowNo handles this only by calibrating whole episodes. Deployed agents that learn in context (memory) or are retrained on their own logs create adaptive data collection; DEC/regret theory covers this only for well-specified model classes.
3. **Hypothesis-class complexity.** VC/DS/Graph-dimension and $\log|\Pi|$ terms in the CoT and IL bounds are astronomically large for transformers; numeric instantiation would be vacuous without data-dependent priors or compression (the supervised-LLM non-vacuous bounds covered by other slices use compression/PAC-Bayes on the *token-level* loss, not agent task success).
4. **Horizon.** Theory says horizon dependence is controllable (horizon-free Hellinger, $T$-independent CoT sample complexity under CoT supervision, poly($H$) outcome-vs-process). Practice shows self-conditioning and misspecification, which the $\Omega(H)$ lower bound captures only in Hellinger.
5. **Rare failures.** Certifying failure rates near $10^{-3}$ needs about $10^3$–$10^4$ i.i.d. episodes per deployment condition, a basic statistical barrier noted in the robotics literature.
6. **Multi-agent systems.** I found no theorem-level generalization bounds for LLM multi-agent systems; existing claims are heuristic.

Open problems worth flagging in the report:
- coverage-based (not cross-entropy-based) certificates for test-time scaling that can be estimated from data;
- PAC-Bayes certificates for RL-fine-tuned LLM agents over environment distributions (an extension of Majumdar-style bounds, using the pre-trained model as prior);
- conformal guarantees under adversarial or strategic inputs;
- generalization to unseen tools/environments with a formal notion of "tool distribution";
- bounds for agents that self-modify through memory.

### Gaps
- I could not find any paper claiming a non-vacuous generalization bound for an LLM agent's *task success*. The absence is a search-based negative result within about 15 tool calls: provisional, not proof of absence.
- I did not survey formal verification / probabilistic model checking of LLM agents (e.g., temporal-logic shields such as arXiv:2512.23738, "Enforcing Temporal Constraints for LLM Agents", surfaced but was not read).

### Reference list (arXiv ids verified via arXiv API this session unless marked)
- Kakade, S. (2003). *On the Sample Complexity of Reinforcement Learning*. PhD thesis, UCL. (not re-verified)
- Azar, M. G., Munos, R., Kappen, H. J. (2013). Minimax PAC bounds on the sample complexity of RL with a generative model. *Machine Learning* 91. (not re-verified)
- Jiang, N., Krishnamurthy, A., Agarwal, A., Langford, J., Schapire, R. (2017). Contextual Decision Processes with Low Bellman Rank are PAC-Learnable. ICML. arXiv:1610.09512
- Jin, C., Liu, Q., Miryoosefi, S. (2021). Bellman Eluder Dimension. NeurIPS. arXiv:2102.00815
- Foster, D. J., Kakade, S. M., Qian, J., Rakhlin, A. (2021). The Statistical Complexity of Interactive Decision Making. arXiv:2112.13487
- Jin, Y., Yang, Z., Wang, Z. (2021). Is Pessimism Provably Efficient for Offline RL? ICML. arXiv:2012.15085
- Xie, T., Cheng, C.-A., Jiang, N., Mineiro, P., Agarwal, A. (2021). Bellman-consistent Pessimism for Offline RL. NeurIPS. arXiv:2106.06926
- Ghosh, D., Rahme, J., Kumar, A., Zhang, A., Adams, R. P., Levine, S. (2021). Why Generalization in RL is Difficult: Epistemic POMDPs and Implicit Partial Observability. NeurIPS. arXiv:2107.06277
- Kirk, R., Zhang, A., Grefenstette, E., Rocktäschel, T. (2023). A Survey of Zero-shot Generalisation in Deep RL. JAIR. arXiv:2111.09794
- Majumdar, A., Farid, A., Sonar, A. (2021). PAC-Bayes Control. IJRR. arXiv:1806.04225; DOI 10.1177/0278364920959444
- Veer, S., Majumdar, A. (2020). Probably Approximately Correct Vision-Based Planning using Motion Primitives. CoRL (PMLR 155). arXiv:2002.12852
- Learning Provably Robust Motion Planners Using Funnel Libraries (Majumdar group). arXiv:2111.08733 (authors not fully verified)
- Failure Prediction with Statistical Guarantees for Vision-Based Robot Control. arXiv:2202.05894 (authors/venue not fully verified)
- Mahajan, A., et al. (2022). Generalization in Cooperative Multi-Agent Systems. arXiv:2202.00104
- Ross, S., Bagnell, J. A. (2010). Efficient Reductions for Imitation Learning. AISTATS. (no arXiv)
- Ross, S., Gordon, G. J., Bagnell, J. A. (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS. arXiv:1011.0686
- Rajaraman, N., Yang, L. F., Jiao, J., Ramchandran, K. (2020). Toward the Fundamental Limits of Imitation Learning. NeurIPS. arXiv:2009.05990
- Rajaraman et al. (2021). Provably Breaking the Quadratic Error Compounding Barrier in Imitation Learning, Optimally. arXiv:2102.12948
- Foster, D. J., Block, A., Misra, D. (2024). Is Behavior Cloning All You Need? Understanding Horizon in Imitation Learning. NeurIPS. arXiv:2407.15007
- Block, A., Jadbabaie, A., Pfrommer, D., Simchowitz, M., Tedrake, R. (2023). Provable Guarantees for Generative Behavior Cloning. NeurIPS. arXiv:2307.14619
- Understanding Behavior Cloning with Action Quantization (2026). arXiv:2603.20538
- Behavior Cloning is Not All You Need: The Optimality of On-Policy Distillation for Noisy Expert Feedback (2026). arXiv:2606.30923
- Autoregressive Learning in Joint KL: Sharp Oracle Bounds and Lower Bounds (2026). arXiv:2605.12316
- Bachmann, G., Nagarajan, V. (2024). The Pitfalls of Next-Token Prediction. ICML. arXiv:2403.06963
- Rohatgi, D., Block, A., Huang, A., Krishnamurthy, A., Foster, D. J. (2025). Computational-Statistical Tradeoffs at the Next-Token Prediction Barrier. arXiv:2502.12465
- Joshi, N., Vardi, G., Block, A., Goel, S., Li, Z. (2025). A Theory of Learning with Autoregressive Chain of Thought. COLT. arXiv:2503.07932
- Hanneke, S., Mehalel, I., Moran, S. (2026). Sample Complexity of Autoregressive Reasoning: Chain-of-Thought vs. End-to-End. arXiv:2604.12013
- Altabaa, A., Lafferty, J., Montasser, O. (2026). Optimal Autoregressive Chain-of-Thought Learning via Bagging. arXiv:2611.21597
- Li, Z. (2026). The Optimal Sample Complexity of Learning Autoregressive Chain-of-Thought. arXiv:2607.07423
- Altabaa, A., Montasser, O., Lafferty, J. (2025). CoT Information: Improved Sample Complexity under Chain-of-Thought Supervision. arXiv:2505.15927
- Doron-Arad, I., Mehalel, I., Mossel, E. (2026). A Theory of Online Learning with Autoregressive Chain-of-Thought Reasoning. arXiv:2605.06819
- Balcan, M.-F., Blum, A., Li, Z., Sharma, D. (2025). On Learning Verifiers and Implications to Chain-of-Thought Reasoning. arXiv:2505.22650
- Sinha, A., et al. (2025/ICLR 2026). The Illusion of Diminishing Returns: Measuring Long Horizon Execution in LLMs. arXiv:2509.09677 (id via web search)
- Huang, A., Block, A., Liu, Q., Jiang, N., et al. (2025). Is Best-of-N the Best of Them? arXiv:2503.21878
- Huang, A., Block, A., Foster, D. J., Rohatgi, D., et al. (2024/ICLR 2025). Self-Improvement in Language Models: The Sharpening Mechanism. arXiv:2412.01951
- Chen, F., Huang, A., Golowich, N., Malladi, S., et al. (2025). The Coverage Principle: How Pre-Training Enables Post-Training. arXiv:2510.15020
- Foster, D. J., Mhammedi, Z., Rohatgi, D. (2025). Is a Good Foundation Necessary for Efficient RL? arXiv:2503.07453
- Jia, Z., Rakhlin, A., Xie, T. (2025). Do We Need to Verify Step by Step? arXiv:2502.10581
- Liu, Z., Hu, H., Zhang, S., Guo, H., Ke, S., Liu, B., Wang, Z. (2024). Reason for Future, Act for Now. ICML (PMLR 235). arXiv:2309.17382 (id via web search)
- Park, C., Liu, X., Ozdaglar, A., Zhang, K. (2024). Do LLM Agents Have Regret? arXiv:2403.16843
- Ren, A. Z., Dixit, A., Bodrova, A., Singh, S., et al. (2023). Robots That Ask For Help (KnowNo). CoRL (PMLR 229). arXiv:2307.01928
- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., Lei, L. (2021/2025). Learn then Test. Ann. Appl. Stat. 19(2). arXiv:2110.01052; DOI 10.1214/24-AOAS1998
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., Schuster, T. (2024). Conformal Risk Control. ICLR. arXiv:2208.02814 (id via reference list)
- Wang, J., et al. Conformal Temporal Logic Planning using LLMs (HERACLEs). arXiv:2309.10092 (authors not verified)
- Liang, K., et al. (2024). Introspective Planning. NeurIPS. arXiv:2402.06529 (authors not verified)
- LBAP: Improved Uncertainty Alignment of LLM Planners using Bayesian Inference. arXiv:2403.13198
- Si, W., et al. (2025). Conformal Constrained Policy Optimization for Cost-Effective LLM Agents. arXiv:2511.11828
- Zhou, X., et al. (2026). Adaptive Stopping for Multi-Turn LLM Reasoning. arXiv:2604.01413
- Ruan, K., et al. (2026). Doomed from the Start: Early Abort of LLM Agent Episodes via a Recall-Controlled Probe Cascade. arXiv:2607.06503
- Gao, Y., Wang, M., Yu, Y. L. (2026). Distribution-Free Uncertainty Quantification for Continuous AI Agent Evaluation. arXiv:2605.19779
- Mehta, A. (2026). When Agents Disagree With Themselves. arXiv:2602.11619
- Doula, A., et al. (2025). SafePath: Conformal Prediction for Safe LLM-Based Autonomous Navigation. arXiv:2505.09427
- Differentiable Conformal Training for LLM Reasoning Factuality (2026). arXiv:2604.20098 (secondary source for Mohri & Hashimoto 2024 and Rubin-Toles et al. 2025)
- The Landscape of Agentic Reinforcement Learning for LLMs: A Survey (2025). arXiv:2509.02547
