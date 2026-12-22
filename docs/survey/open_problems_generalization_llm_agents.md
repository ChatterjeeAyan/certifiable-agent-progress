# Open problems in generalization guarantees for LLMs and agents

Companion to *Generalization bounds for LLMs and agents* (30 Nov 2026). Each problem below was screened for prior work: 26 keyword queries against OpenAlex and arXiv in round 1 and 22 in round 2 (857 hits, 2023–2026), with a model-assisted relevance screen and a manual read of every flagged overlap. "Open" means the screen found no paper that solves the stated problem. It does **not** prove the problem is unpublished: workshop papers, unindexed OpenReview submissions, industry reports and very recent preprints can be missed. The nearest prior work found for each problem is in `open_problems_nearest_prior_work.csv`.

## Summary ranking

| # | Problem | Impact | Screen verdict | Tractability (1–2 yr) |
|---|---|---|---|---|
| 1 | Episode-level certificates for multi-turn LLM agents | Very high | Partially addressed (single-turn and robot analogues only) | High |
| 2 | Generalization under agent-induced (performative) shift | Very high | Open | Medium |
| 3 | From token-level certificates to downstream-task certificates | High | Open | Medium |
| 4 | Certifying the deployed model rather than a surrogate | High | Open for LLMs | Medium–low |
| 5 | Charging for the prior: end-to-end pretraining + adaptation bounds | High (explanatory) | Open | Medium |
| 6 | Certified generalization to unseen tools and APIs | High | Open | Medium |
| 7 | True-reward certificates for RLVR under imperfect verifiers, with Goodhart pressure | High | Open as stated | High |
| 8 | Certified long-horizon extrapolation under dependent step errors | Medium–high | Partially addressed | Medium |
| 9 | Distribution-level certificates under adaptive adversaries (prompt injection) | High | Partially addressed | Medium–low |
| 10 | Rare-failure certification with variance reduction | High (safety) | Partially addressed | Medium |

---

## 1. Episode-level certificates for multi-turn LLM agents

**Problem.** Give a computed, non-vacuous high-probability lower bound on the expected task success of an LLM agent over a distribution of environments (repositories, websites, workflows). The pretrained model plays the role of the prior, the agent-specific choice (scaffold, prompt, tool policy, adapter) is the hypothesis, and whole episodes are the iid samples.

**Why it matters.** Practitioners report agent success rates on benchmarks such as SWE-bench-style task pools, but nothing certifies the rate on new tasks from the same distribution after the scaffold was tuned on those tasks. Scaffold and prompt search is heavy adaptive selection, which is exactly what a PAC-Bayes or Occam bound accounts for.

**Nearest work.** Single-turn RLVR compression bounds (Zhu, Alur & Kang 2026, arXiv:2607.14506); PAC-Bayes control for small robot policies over environment distributions (Majumdar et al. 2021, arXiv:1806.04225); prompt-level PAC-Bayes (Akinwande et al., arXiv:2310.03957; "Prompts generalize with low data", 2025, [W4415313767](https://openalex.org/W4415313767)); anytime-valid gates for self-evolving agents ([W7167043588](https://openalex.org/W7167043588)); tight risk certificates for deep actor-critics ([W4414586952](https://openalex.org/W4414586952)). None of these certifies multi-turn LLM-agent success across environments.

**Key quantitative constraint (computed here).** Episodes are expensive, so the sample size is hundreds to thousands, not billions of tokens. The table below shows the Occam/kl-inverse certificate for an agent with 60% empirical success at δ = 0.05.

| hypothesis description length | N = 200 | N = 500 | N = 2,000 | N = 10,000 |
|---|---|---|---|---|
| 0 bits (fixed agent, holdout) | 0.474 | 0.518 | 0.557 | 0.580 |
| 64 bits | 0.261 | 0.376 | 0.486 | 0.549 |
| 256 bits | 0.074 | 0.205 | 0.387 | 0.504 |
| 1,024 bits | 0.001 | 0.031 | 0.210 | 0.412 |
| 8,192 bits | 0.000 | 0.000 | 0.003 | 0.140 |

The implication is that **episode-level certificates are only informative if the selected hypothesis costs tens to a few hundred bits**. That likely rules out adapters at current episode budgets. A rough estimate, not taken from the paper: a 14,796× compression of a rank-8 LoRA on a 7B model still leaves on the order of 10⁴ bits and points to scaffolds and prompts coded under an LLM-likelihood prior. Finding hypothesis spaces that are both expressive enough to improve agents and cheap enough in bits to certify is itself the research problem.

**First attack.** Define the scaffold space as programs or prompts written by an LLM. Use that LLM's log-likelihood as the prior, and run a kl-inverse Occam bound with episodes as samples. Report the certificate beside the benchmark score on a task pool split by repository or website, to respect environment-level iid.

## 2. Generalization under agent-induced (performative) shift

**Problem.** Every current guarantee assumes the evaluation distribution does not depend on the deployed hypothesis. Agents violate this: they edit codebases, post content that other agents read, change user behaviour and reshape their own tool outputs. The task is a certified bound on risk under the distribution the agent itself induces, $R_{\mathcal D(\theta)}(\theta)$, from data collected under $\mathcal D(\theta_0)$.

**Nearest work.** Performative prediction (Perdomo et al. 2020, arXiv:2002.06673) and its inference extensions (arXiv:2602.03049) give asymptotic or optimisation results for prediction models, not certificates for LLM agents. Certified deployment for model-free RL policies (SPoRt, [W4414360393](https://openalex.org/W4414360393)) assumes a static environment. Non-exchangeable conformal methods (arXiv:2402.00707) handle generic shift but not shift caused by the agent.

**Formal target.** A bound of the form $R_{\mathcal D(\theta)}(\theta) \le \hat R_{S\sim\mathcal D(\theta_0)}(\theta) + \mathrm{comp}(\theta)/\sqrt{N} + L\,\varepsilon\, d(\theta,\theta_0)$. Here $\varepsilon$ is a distribution-map sensitivity that must be *estimated with confidence* from staged deployments. An alternative target is an impossibility result showing which interaction structures make such certificates unattainable.

**Why it is hard.** The sensitivity parameter is not identifiable from a single deployment, and multi-agent feedback loops make it non-stationary.

## 3. From token-level certificates to downstream-task certificates

**Problem.** The tightest LLM certificates bound conditional next-token NLL (Lotfi et al. 2024, arXiv:2407.18158; Finzi et al. 2025, arXiv:2504.15208). No result converts them into a certified bound on accuracy for a downstream task (question answering, code correctness) for the same model.

**Nearest work.** Same-loss/different-downstream studies (2023) show empirically that pretraining loss does not determine downstream accuracy. Certifiable few-shot transfer (arXiv:2502.06970) and transfer bounds for adversarial robustness are adjacent but not this reduction.

**Formal target.** A reduction $\mathrm{Err}_{\text{task}} \le g\big(B_{\text{token}},\; \chi^2(\mathcal D_{\text{task}} \Vert \mathcal D_{\text{pre}}),\; \text{answer-format margin}\big)$, where the density-ratio or coverage term measures how much of the task distribution sits inside the pretraining distribution. The missing piece is an *estimable* version of that ratio. Answer-string likelihood under a reference LM is one candidate.

**Why it matters.** It would close the gap the report identifies: current certificates bound the right kind of quantity for the wrong object.

## 4. Certifying the deployed model rather than a surrogate

**Problem.** Every verified non-vacuous LLM certificate applies to a quantized, compressed, smoothed or stochastic surrogate. The deployed full-precision model is not certified.

**Nearest work.** Data-dependent partition bounds on unmodified ImageNet networks (Than & Phan 2025, arXiv:2503.07325), whose non-vacuity is disputed (Bazinet et al. 2026, arXiv:2602.23128). Representation-quality bounds for deterministic ResNets ([W7222956153](https://openalex.org/W7222956153)). Behavioural capacity certificates for *quantized* LMs ([W7214934932](https://openalex.org/W7214934932)). The empirical quantization-gap term in Finzi et al.

**Gap and subtlety.** An obvious route bounds the deployed–surrogate disagreement, e.g. a KL estimate on fresh unlabelled text. That disagreement is label-free and cheap to estimate, but the fresh text makes the result partly a holdout estimate. The open question is whether the gap can be certified **without fresh data**, through a perturbation-stability argument on the training sample. Gastpar et al. (arXiv:2309.13658) limit what a sample-and-hypothesis-only bound can achieve, so any positive result needs algorithm-dependent information.

## 5. Charging for the prior: end-to-end pretraining + adaptation bounds

**Problem.** Fine-tuning, judge and prompt certificates treat the pretrained model as a free prior. That makes them tight but moves the explanation into the prior (Picard-Weibel et al. 2025, arXiv:2503.08231). An end-to-end bound would pay for the prior with the pretraining tokens (via a token-level bound) and for the adaptation with the fine-tuning data, under a single confidence budget.

**Nearest work.** PAC-Bayes for LLM judges (Lamb, Torr & Rudner 2026, arXiv:2611.20818); asymmetric low-rank adapter bounds ([W4415312035](https://openalex.org/W4415312035)). Both take the base model as given.

**Formal target.** A hierarchical or recursive PAC-Bayes statement (in the spirit of Recursive PAC-Bayes, arXiv:2405.14681) whose first stage is a token-level martingale bound on pretraining and whose second stage is a task-level bound with a KL to the first-stage posterior. The scientific payoff is an explicit accounting of how much of downstream generalization is "bought" by pretraining data versus adaptation data.

## 6. Certified generalization to unseen tools and APIs

**Problem.** Bound an agent's performance on *new* tools drawn from a distribution over APIs and documentation, after training or tuning on a finite set of tools. Each tool is treated as a task, as in meta-learning PAC-Bayes.

**Nearest work.** Fast-rate multi-task and meta-learning PAC-Bayes bounds ([W4415328954](https://openalex.org/W4415328954)) supply the machinery. STUN-Bench ([W7239407415](https://openalex.org/W7239407415)) measures truly unseen tools empirically. PAC-Bayes analysis of prompt-conditioned LMs as learners ([W7165689865](https://openalex.org/W7165689865)) is adjacent. None combines the two.

**Formal target.** A two-level bound with tools as the outer sample and episodes per tool as the inner sample. Its complexity term charges for how much the agent's tool-use policy depends on individual tool identities rather than on documentation. That gives a theoretical handle on "documentation-driven" versus "memorised" tool use.

## 7. True-reward certificates for RLVR under imperfect verifiers, with Goodhart pressure

**Problem.** The non-vacuous RLVR certificate (arXiv:2607.14506) bounds the *verifier's* reward. When the verifier has false positives, the policy is optimised toward them, so the verifier's error rate on the trained policy's outputs exceeds its rate on base-model outputs. The task is a bound on *true* success that accounts for this optimisation pressure.

**Nearest work.** Noisy-verifier corrections for RLVR (arXiv:2510.00915; arXiv:2601.04411). Analyses of verifier errors and reward hacking ([W7214720625](https://openalex.org/W7214720625)). Test-time allocation under imperfect verifiers (arXiv:2610.23255). None gives a generalization certificate on true reward.

**Formal target.** $R_{\text{true}}(h) \ge \underline{R}_{\text{verifier}}(h) - \overline{\mathrm{FP}}(h)$. Here $\overline{\mathrm{FP}}(h)$ is an upper confidence bound on the verifier false-positive rate *for the selected policy*, obtained either from a small gold-labelled set via prediction-powered inference (arXiv:2301.09633) or, more ambitiously, from a bound on how much optimisation can inflate the false-positive rate as a function of the policy's KL from the base model.

**Tractability.** High. Most components exist, and the second route would be a new theoretical result.

## 8. Certified long-horizon extrapolation under dependent step errors

**Problem.** Long-horizon success is usually extrapolated as $p^H$, which assumes independent steps. Errors that feed back into context (self-conditioning, reported by Sinha et al., arXiv:2509.09677) break that assumption. The task is a finite-sample *lower* bound on H-step success estimated from shorter-horizon runs, under explicit and testable dependence assumptions, together with an impossibility result for the assumption-free case.

**Nearest work.** Absorbing-Markov-chain reliability fits for agent traces ([W7157079262](https://openalex.org/W7157079262)) go beyond $p^H$ but are estimates, not certificates. Horizon-free behaviour cloning under realizability (Foster et al., arXiv:2407.15007) and the $\Omega(H)$ misspecification lower bound (Rohatgi et al., arXiv:2502.12465) bracket the theory.

## 9. Distribution-level certificates under adaptive adversaries

**Problem.** Give PAC or conformal guarantees on task success and harm when an adaptive adversary controls an ε-fraction of tool outputs or retrieved documents (prompt injection), rather than certifying robustness of a single input.

**Nearest work.** Randomized-smoothing and leakage bounds for prompt-injection resilience ([W7154604360](https://openalex.org/W7154604360)) are per-input certificates. Classical Huber-contamination theory is not specialised to agents.

**Why it is hard.** Exchangeability, which every conformal guarantee needs, fails by construction against an adaptive adversary, so a different validity notion is required, such as game-theoretic or online-learning-style regret certificates.

## 10. Rare-failure certification with variance reduction

**Problem.** Certifying a failure rate near $10^{-3}$ by Clopper–Pearson needs thousands of episodes per deployment condition. The task is finite-sample-valid certificates that use importance sampling from adversarial red-team generators, or prediction-powered inference with simulators and LLM judges, to cut that requirement substantially.

**Nearest work.** Rare-event estimation via iterative unalignment ([W7214054367](https://openalex.org/W7214054367)) and accelerated prompt stress testing ([W7128778611](https://openalex.org/W7128778611)) are estimators without finite-sample validity. Trajectory-level conformal risk certification ([W7201854174](https://openalex.org/W7201854174)) and conformal risk-controlled GUI agents (CORA, [W7154117394](https://openalex.org/W7154117394)) are valid but do not reduce variance.

**Point to exploit.** LLM red-team proposals have tractable likelihoods, so importance weights are computable *if* the deployment distribution is also specified generatively, e.g. by a user simulator. The open part is linking a simulator-defined distribution to real users with a certified discrepancy term.

---

## Candidates screened out or largely addressed

These looked promising but already have close 2025–2026 work. Remaining contributions would be incremental.

- **Bounds that charge for adaptive test-time compute.** A 2026 preprint gives anytime-valid PAC-Bayes certificates for adaptive test-time scaling ([W7235225797](https://openalex.org/W7235225797)); see also PAC-Bayes theory of adaptive depth ([W7154936611](https://openalex.org/W7154936611)).
- **RLVR "ceilings" from base-model coverage.** Pass@1-versus-pass@k trade-off theorems (arXiv:2610.39295) and prediction of post-training agent performance from base models ([W7221053963](https://openalex.org/W7221053963)).
- **Statistical gates for self-modifying agents.** Several anytime-valid acceptance-test frameworks ([W7167043588](https://openalex.org/W7167043588), [W7164069099](https://openalex.org/W7164069099), [W7225727441](https://openalex.org/W7225727441)). A genuine *generalization* bound that charges for accumulated memory's description length remains open but is narrower.
- **Compositional certificates for multi-component pipelines.** Correlated-failure models ([W7208770165](https://openalex.org/W7208770165)), trajectory-risk certification for modular agents ([W7201854174](https://openalex.org/W7201854174)) and bounds on compositional incoherence ([W7162757601](https://openalex.org/W7162757601)).
- **Contamination-aware evaluation.** Detectability limits ([W7202159916](https://openalex.org/W7202159916)) and sensitivity bounds on score inflation (CleanScore, arXiv:2609.22183) cover the evaluation side. A contamination-corrected *training-side* Occam bound is still open.

## Method and limits of the novelty screen

- **Search.** Two rounds of keyword queries to OpenAlex (publication date ≥ 2023 in round 1, ≥ 2024 in round 2) and the arXiv API, two to three phrasings per problem: 857 records with abstracts.
- **Screening.** A reasoning model flagged records that directly address each problem statement. Every flagged overlap is listed in `open_problems_nearest_prior_work.csv` with a one-line reason, and the verdicts above were set after reading those entries. Screening relied on abstracts only.
- **Not covered.** OpenReview-only submissions, workshop papers without indexing, industry technical reports, and anything posted in the last few weeks.
- **Feasibility table.** Computed with the kl-inverse Occam bound $\mathrm{kl}(\hat r\Vert r) \le [k\ln 2 + \ln(2\sqrt N/\delta)]/N$ at $\hat r = 0.40$ empirical failure and δ = 0.05 (`agent_episode_bound_feasibility.csv`).
