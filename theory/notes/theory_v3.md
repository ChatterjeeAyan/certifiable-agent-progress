# Theory v3: the additive $b/n$ term for every certifier, heterogeneous repository gains, the Maurer–Pontil constant, and the sealed-holdout objection

*Companion to "How much of agent-benchmark progress is certifiable?" (ICML 2027 submission). Extends `theory_v2.md` (§A–§C, Theorems A.1–C.3). Notation, Model C, Model T, Assumptions A1–A3 and all earlier numbering are unchanged. Every number below was produced by the scripts `sim1_needle_bn.py`, `sim2_heterogeneous.py`, `sim3_maurer_pontil.py` and `sim4_holdout.py`; the CSVs are in `sim_v3_out/`. Throughout, $\delta=0.05$ unless stated otherwise, and $\alpha=\delta2^{-b}$.*

---

## §0 Summary

| Target | Result | Status |
|---|---|---|
| (1) General $b/n$ lower bound | **Theorem A.5.** For *every* $\delta$-valid certifier of $\mu_{\rm env}$ (randomized or not, monotone or not, Occam or not, using all task-level data), certifying a needle among $K=2^k$ candidates with power $1-\beta$ requires $n\log_2(1+\varepsilon/p)\ge k+\log_2\frac1\delta-\log_2\frac1{1-\beta-\delta}$. The Occam product certificate attains this up to $\log_2\frac1{1-\beta-\delta}$ ($0.074$ bits at $\beta=0$). **Corollary A.6:** every valid certifier implicitly defines a sub-probability prior $\hat\pi$ and pays $\log_2(1/\hat\pi(\ell))$ bits (a Kraft inequality). **Corollary A.7:** the two-level rate $\Theta(\sqrt{\sigma^2D_{\rm eff}b/N}+b/n)$ holds for all certifiers. **Corollary A.8:** for $2^k$ candidate *pairs*, no certifier has power one at repository level unless $k\le n-\log_2\frac1\delta+\log_2\frac1{1-\delta}$ ($7.75$ bits at $n=12$). | proved; FLAG 2 closed; checked exactly |
| (2) Heterogeneous gains | **Theorem B.4.** For i.i.d. per-repository gains $g_j\sim G$, the extremal null is the *Kelly projection* $F^*_G=G/(1+\lambda^*x)+w\,\delta_{-1}$. For every certifier, $\alpha\ge\mathbb E_G[T\prod_j(1+\lambda^*g_j)^{-1}]$. Hence the budget is the $\beta$-quantile of $\sum_j\log_2(1+\lambda^*g_j)$ minus $\log_2\frac1\delta$, achieved by the product certificate and optimal over all certifiers to within a gap of at most $\min_\eta[(s_{\beta+\eta}-s'_\beta)/\ln2+\log_2\frac1\eta]$ bits, which is $O(\log n)$. For nonnegative gains, $\lambda^*=1$ and the budget is governed by $\sum_j\log_2(1+g_j)$. **Theorem B.5:** pointwise version for monotone, permutation-invariant tests, $\sum_j\log_2(1+d_j)\le\log_2\frac1{\alpha^*(d)}\le\sum_j\log_2(1+d_j)+\Gamma^*(d)$, with a computable $\Gamma^*$; non-monotone tests break any such characterization (separating example). **Proposition B.6:** binary single-run converse via $c_m(\varepsilon)$, exact at $\varepsilon=1$. | proved; FLAG 3 closed in the i.i.d.-alternative sense, sharpened pointwise; FLAG 4 closed |
| (3) Maurer–Pontil | Thm 10, eq. (4) of arXiv:0907.3740 is $\Pr(\sqrt{V_n}>\sqrt{\mathbb EV_n}+\sqrt{2\ln(1/\delta)/(n-1)})\le\delta$, exactly as used in Thm A.1(c). Re-derived from the self-bounding inequality; the constant is correct and **Theorem A.1(c) needs no change**. | verified from primary source; FLAG 1 closed |
| (4) Sealed holdout | **Theorem D.1** (clean wins, exact): full sample certifies iff $n_{10}\ge\lceil b+\log_2(2/\delta)\rceil$, holdout iff $n^H_{10}\ge\lceil\log_2(2/\delta)\rceil$. Full sample is at least as powerful at power $1-\beta$ iff $\lceil b+c\rceil\le k^*(\phi,\beta)$, which gives $b\le5.68$ bits at $\phi=\frac12$, $\beta=\frac12$. **Theorem D.2** (Gaussian regime, asymptotically exact): full sample at least as powerful iff $b\le b^*_G(\phi,\beta)=\log_2\big(\delta/\bar\Phi((z_\delta+z_\beta)/\sqrt\phi-z_\beta)\big)$, which is $2.32$ bits at $\phi=\frac12,\beta=\frac12$ and does not depend on $N$. **Proposition D.3:** the holdout is strictly better exactly when the prior does not compress the search ($b>b^*$) and its own selection is reliable; it is the only valid option when $b$ is not pre-registered. | proved; exact finite-$N$ computations converge to both limits |

---

## §A.5 The additive $b/n$ term holds for every certifier

### A.5.1 Setting

A *certifier* for $K$ candidates is a measurable map $(\text{data},U)\mapsto(\hat\jmath,L)$, with $U$ independent randomness. It is *$\delta$-valid for $\mu_{\rm env}$ over Model C* if $\Pr(\mu_{\rm env}(h_{\hat\jmath})\ge L)\ge1-\delta$ for every instance of Model C. Nothing else is assumed: no union bound, no monotonicity, no dependence only on cluster means.

**Lemma A.4 (mixture domination).** Let $Q_0=qQ_++(1-q)Q_-$ with $q\in(0,1]$ be laws of one environment's data for one candidate. Suppose that under $P_0$ the candidates' environment data are independent, with candidate $\ell$'s environments i.i.d. $Q_0$, and that $P_\ell$ differs from $P_0$ only in that candidate $\ell$'s environments are i.i.d. $Q_+$. Then $dP_\ell/dP_0\le q^{-n}$, so $P_\ell(A)\le q^{-n}P_0(A)$ for every event $A$ in $(\text{data},U)$.

*Proof.* $Q_0\ge qQ_+$ gives $dQ_+/dQ_0\le1/q$. The likelihood ratio is a product of $n$ such factors, and $U$ has the same law under both. $\square$

### A.5.2 The theorem

**Construction.** Fix $p\in(0,1)$, $\varepsilon\in(0,1-p]$, $n$, and $K=2^k$. Let $Q_+$ be **any** law of an environment's task data whose environment mean is $p+\varepsilon$. Examples: every task scores $p+\varepsilon$ (fractional scores); tasks i.i.d. $\mathrm{Bern}(p+\varepsilon)$ (binary single-run outcomes); or any $(\sigma^2,\rho,m)$ structure. Let $Q_-$ be "the candidate scores $0$ on every task", and $q=p/(p+\varepsilon)$.
- Under $P_0$, each (environment, candidate) pair independently draws $Q_+$ with probability $q$ and $Q_-$ otherwise, so every candidate has $\mu_{\rm env}=q(p+\varepsilon)=p$.
- Under $P_\ell$, candidate $\ell$ always draws $Q_+$, so $\mu_{\rm env}(\ell)=p+\varepsilon$.

Environments are i.i.d. under both laws, and outcomes may be binary, so these are instances of Model C.

**Theorem A.5 (additive term for all certifiers).** Every $\delta$-valid certifier satisfies
$$\sum_{\ell=1}^K P_\ell(L>p,\ \hat\jmath=\ell)\ \le\ \delta\Big(1+\frac\varepsilon p\Big)^n.\tag{A.6}$$
Consequently, if the average power is $\frac1K\sum_\ell P_\ell(L>p)\ge1-\beta$, then
$$n\log_2\Big(1+\frac\varepsilon p\Big)\ \ge\ k+\log_2\frac1\delta-\log_2\frac1{1-\beta-\delta\,\mathbb 1[K\ge2]}.\tag{A.7}$$
In particular, $\varepsilon\ge p\,\big(k\ln2+\ln\frac1\delta-\ln\frac1{1-\beta-\delta}\big)/n$.

Conversely, the Occam **product certificate** $L_h=(\delta\pi(h)\prod_jZ_j(h))^{1/n}$ is valid over Model C. With a uniform prior and any selection, if $Q_+$ is deterministic it certifies the needle with probability one whenever $n\log_2(1+\varepsilon/p)>k+\log_2\frac1\delta$. The converse (A.7) is therefore attained up to $\log_2\frac1{1-\beta-\delta}$ bits ($0.074$ at $\beta=0$).

*Proof.* Let $S=\{L>p\}$.
- Validity at $P_0$, where every candidate has mean $p$, gives $P_0(S)\le\delta$.
- The events $\{S,\hat\jmath=\ell\}$ are disjoint across $\ell$. By Lemma A.4, $\sum_\ell P_\ell(S,\hat\jmath=\ell)\le q^{-n}\sum_\ell P_0(S,\hat\jmath=\ell)\le q^{-n}\delta$, which is (A.6).
- Under $P_\ell$ every $\ell'\ne\ell$ has mean $p$. So $\{S,\hat\jmath\ne\ell\}$ is a validity failure, and validity at $P_\ell$ gives $P_\ell(S,\hat\jmath\ne\ell)\le\delta$; for $K=1$ this event is empty. Hence $P_\ell(S,\hat\jmath=\ell)\ge P_\ell(S)-\delta\mathbb 1[K\ge2]$. Averaging and combining with (A.6) gives $K(1-\beta-\delta\mathbb 1[K\ge2])\le\delta q^{-n}$. Take $\log_2$, and for the first-order form use $\ln(1+x)\le x$.
- *Achievability.* For fixed $h$, $\mathbb E\prod_jZ_j=\mu^n$ by independence across environments. Markov's inequality gives $\Pr(\prod_jZ_j\ge\mu^n/\alpha)\le\alpha$, and $L_h>\mu\iff\prod_jZ_j>\mu^n/\alpha$. A union bound with $\alpha_h=\delta\pi(h)$ gives validity. Under $P_\ell$ with deterministic $Q_+$, $\prod_jZ_j(\ell)=(p+\varepsilon)^n$, so $L_\ell>p\iff n\log_2(1+\varepsilon/p)>k+\log_2(1/\delta)$; bound-maximizing selection then returns a certificate $\ge L_\ell$. $\square$

**Corollary A.6 (every valid certifier is Occam in disguise).** For any $\delta$-valid certifier, define its *implied prior* $\hat\pi(\ell)=P_0(L>p,\hat\jmath=\ell)/\delta$. Then $\sum_\ell\hat\pi(\ell)\le1$ (Kraft), and $P_\ell(L>p,\hat\jmath=\ell)\le\delta\,\hat\pi(\ell)\,(1+\varepsilon/p)^n$. Power $1-\beta_\ell$ at needle $\ell$ therefore requires
$$n\log_2(1+\varepsilon/p)\ \ge\ \log_2\frac1{\hat\pi(\ell)}+\log_2\frac1\delta-\log_2\frac1{1-\beta_\ell-\delta}.$$
The description-length charge is not an artifact of the union bound: no certifier, Occam or otherwise, avoids paying $\log_2(1/\hat\pi(\ell))$ bits against $n$ environments.

**Corollary A.7 (two-level rate for all certifiers; replaces Cor A.4(iii)).** Fix needle parameters $(p,\sigma^2,\rho,m)$; $Q_+$ in Theorem A.5 can carry any of them. For every certifier that is $\delta$-valid over Model C and has average power $1-\beta$ over $2^k$ needles,
$$\varepsilon\ \ge\ \max\Big\{\sqrt{\tfrac{\sigma^2D_{\rm eff}\Lambda_k}{C_pN}}\ (\text{Thm A.2}),\ \ p\big(2^{(k+\log_2\frac1\delta-\log_2\frac1{1-\beta-\delta})/n}-1\big)\ (\text{Thm A.5})\Big\}\ \ge\ \tfrac12\Big(\sqrt{\tfrac{\sigma^2D_{\rm eff}\Lambda_k}{C_pN}}+\tfrac{p(k\ln 2-O(1))}{n}\Big),$$
whenever the first term is in the range of Thm A.2 ($\le a^2$ after squaring). Together with Thm A.1(b), whose additive term is $7L/(3(n-1))$, the environment-level rate is $\Theta(\sqrt{\sigma^2D_{\rm eff}b/N}+b/n)$ **for all certifiers**, not only Occam-type, $D$-measurable ones. FLAG 2 of v2 is closed.

*SWE-bench geometry* (`sim1_rate_swe.csv`; $n=12$, $m=42$, $\rho=0.036$, $p=\frac12$, power $\frac12$). At $k=8$ the variance lower bound is $0.057$, but the additive lower bound is $0.453$. At $k\ge15$, no needle with $p+\varepsilon\le1$ is certifiable by any certifier. For repository-level claims on Verified, the binding constraint is the $b/n$ term, not variance.

**Corollary A.8 (pairs; Prop. 1 for every certifier in the minimax sense).** Apply Lemma A.4 to $K$ disjoint pairs $(A_\ell,B_\ell)$, using the two-type environment of Thm B.1(iii) per pair, with $Q_+$: $A$ solves a fraction $\varepsilon$, $B$ none; $Q_-$: $A$ none, $B$ all; and $q=1/(1+\varepsilon)$. Binary outcomes are allowed. Every certifier that is $\delta$-valid for $\Delta_{\rm env}$ and has average power $1-\beta$ over the $K$ needle pairs needs
$$n\log_2(1+\varepsilon)\ \ge\ k+\log_2\tfrac1\delta-\log_2\tfrac1{1-\beta-\delta}.$$
At $\varepsilon=1$ and $\beta=0$ this is $k\le n-\log_2\frac1\delta+\log_2\frac1{1-\delta}$: $7.75$ bits at $n=12$ and $36.75$ at $n=41$. This is the 7.68-bit limit of Prop. 1 plus $0.074$ bits, now for **any** certifier, at the price of being a minimax (needle-averaged) statement rather than a per-observation one. Prop. 1 itself (per observation, top-monotone) is unchanged.

**Remark A.9 (what the additive term measures; a separating model class).**
- The proof uses only that Model C allows environments in which the candidate fails completely. If $Q_-$ scores $p-r$ instead of $0$, then $q=r/(r+\varepsilon)$ and the bound reads $n\log_2(1+\varepsilon/r)\ge\cdots$. The additive term is therefore (downside range $r$) $\times\,(b\ln2+\ln\frac1\delta)/n$.
- It is a property of the nonparametric class, not of Occam certificates. If validity is required only over a Gaussian location model with known variance $\sigma_Z^2$, the Bonferroni $z$-certificate has width $\sigma_Z\sqrt{2(b\ln2+\ln\frac1\delta)/n}$ and no additive term.
- No certifier beats $b/n$ over Model C (Theorem A.5). Restricting the model class (bounded downside, known variance) can.

**Numerical check** (`sim1_thresholds.csv`, `sim1_mc.csv`).
- At $p=\frac12$ and $\beta=0$, the minimal certifiable $\varepsilon$ from the converse (A.7) and from the Occam product certificate agree to within 1.2% for every $(n,k)$ with $n\in\{12,41,100,500\}$ and $k\in\{0,4,8,15,30\}$. Examples: $n=41$, $k=8$: $0.1150$ vs $0.1158$; $n=12$, $k=4$: $0.3051$ vs $0.3086$; $k=0$: identical.
- The Chernoff-kl and EB Occam certificates need $0.3110$ and more than $1-p$ (at $n=41,k=8$), respectively; this is the $b/n$ inefficiency of non-product certificates.
- At $n=12$ and $k\ge8$, the converse already exceeds $1-p=0.5$: no certifier can certify any needle.
- The change-of-measure step (A.6) holds **with equality** for the instance-specific Šidák certifier ("certify if some candidate scored $p+\varepsilon$ everywhere"); exact closed forms agree with Monte Carlo ($2\times10^4$ replications) within 3 s.e. in all 9 rows. The inequality is tight.

---

## §B.4–B.6 Heterogeneous per-repository gains

Setting: per-environment differences $D_j=Z_j(A)-Z_j(B)\in[-1,1]$, i.i.d. across environments; $H_0:\Delta_{\rm env}\le0$; level $\alpha=\delta2^{-b}$.

### B.4 Exact budget for i.i.d. heterogeneous alternatives (all certifiers)

Let $G$ be a law of per-environment gains on $(-1,1]$ with $\mathbb E_GD>0$. In the instance, environments have deterministic scores $(Y(A),Y(B))=(D^+,D^-)$ on every task, so the observation is a function of $D$ and of independent cluster sizes. Binary outcomes are treated in Remark B.4.1. Define
$$\lambda^*=\arg\max_{\lambda\in[0,1]}\mathbb E_G\ln(1+\lambda D),\qquad S_n=\sum_{j=1}^n\ln(1+\lambda^*D_j).$$
Here $\lambda^*=1$ iff $\mathbb E_G[D/(1+D)]\ge0$, in particular whenever $G$ is supported on $[0,1]$; and $\lambda^*>0$ because the derivative at $0$ is $\mathbb E_GD>0$. Define the **Kelly projection**
$$F^*_G(dx)=\frac{G(dx)}{1+\lambda^*x}+w\,\delta_{-1}(dx),\qquad w=1-\mathbb E_G\Big[\frac1{1+\lambda^*D}\Big].$$

**Lemma B.3.** $F^*_G$ is a probability law on $[-1,1]$ with mean $0$, so it lies in $H_0$ and is an instance of Model C. On $\operatorname{supp}G$, $dG/dF^*_G=1+\lambda^*x$.

*Proof.*
- *Interior case, $\lambda^*<1$.* The first-order condition is $\mathbb E_G[D/(1+\lambda^*D)]=0$. So the mass is $\mathbb E_G[1/(1+\lambda^*D)]=1-\lambda^*\mathbb E_G[D/(1+\lambda^*D)]=1$, $w=0$, and the mean is $\mathbb E_G[D/(1+\lambda^*D)]=0$.
- *Boundary case, $\lambda^*=1$.* KKT gives $w=\mathbb E_G[D/(1+D)]\ge0$, and the mass is $\mathbb E_G[\frac1{1+D}]+\mathbb E_G[\frac D{1+D}]=1$. The mean is $\mathbb E_G[\frac D{1+D}]-w=0$.
- Positivity of $1+\lambda^*x$ on $\operatorname{supp}G$ uses $G(\{-1\})=0$. $\square$

For $G=\delta_\varepsilon$ this is exactly the instance of Thm B.1(iii): mass $1/(1+\varepsilon)$ at $\varepsilon$ and $\varepsilon/(1+\varepsilon)$ at $-1$.

**Theorem B.4 (heterogeneous gains).** Let $T$ be any test of $H_0$ that is valid at level $\alpha$ over Model C and is a function of $(\text{data},U)$; randomized, non-monotone and full-observation tests are all allowed.

(a) *Change of measure.* $\alpha\ \ge\ P_{F^*}(T=1)\ \ge\ \mathbb E_G\big[T\,e^{-S_n}\big]$.

(b) *Converse.* If $P_G(T=1)\ge1-\beta$, then $\alpha\ge A_\beta:=\min\{\mathbb E_G[\varphi e^{-S_n}]:0\le\varphi\le1,\ \mathbb E_G\varphi\ge1-\beta\}$. For every $\eta\in(0,1-\beta)$, $A_\beta\ge\eta\,e^{-s_{\beta+\eta}}$, where $s_q=\inf\{s:P_G(S_n\le s)\ge q\}$. In bits:
$$b\ \le\ \log_2\frac1{A_\beta}-\log_2\frac1\delta\ \le\ \min_{\eta}\Big[\frac{s_{\beta+\eta}}{\ln2}+\log_2\frac1\eta\Big]-\log_2\frac1\delta .$$

(c) *Achievability.* The product test $T_{\lambda^*}=\mathbb 1\{\prod_j(1+\lambda^*D_j)\ge1/\alpha\}$ is valid over Model C (Markov's inequality, as in B.1(i), since $\mathbb E(1+\lambda^*D)\le1$ under $H_0$). Its power is at least $1-\beta$ iff
$$b\ \le\ \frac{s'_\beta}{\ln2}-\log_2\frac1\delta,\qquad s'_\beta=\sup\{s:P_G(S_n\ge s)\ge1-\beta\}.$$
Without knowing $\lambda^*$, the **universal mixture** $M=\int_0^1\prod_j(1+\lambda D_j)\,\mathrm{Beta}(\frac12,\frac12)(d\lambda)$ is valid. It satisfies $\log_2M\ge\max_{\lambda\in[0,1]}\sum_j\log_2(1+\lambda D_j)-\frac12\log_2(n+1)-1$ for **every** $d$; this is Cover's universal-portfolio bound for two assets, cash and the asset with return $1+D$.

(d) *Gap.* $0\le\log_2\frac1{A_\beta}-\frac{s'_\beta}{\ln2}\le\min_\eta\big[(s_{\beta+\eta}-s'_\beta)/\ln2+\log_2\frac1\eta\big]$.
- Constant gain ($G=\delta_\varepsilon$): the gap is exactly $\log_2\frac1{1-\beta}$, which is $0$ at $\beta=0$ and recovers B.1(iv).
- If $v=\mathrm{Var}_G\ln(1+\lambda^*D)>0$, the Berry–Esseen theorem with $\eta=n^{-1/2}$ gives gap $\le\frac12\log_2n+O(1)$ **[FLAG 6]**.

*Proof.*
- (a) Realize $F^*$ and $G$ as Model C instances with deterministic scores; $F^*\in H_0$ by Lemma B.3. Then $\alpha\ge P_{F^*}(T=1)\ge P_{F^*}(T=1,\ D\in(\operatorname{supp}G)^n)=\mathbb E_G[T\prod_j(dF^*/dG)(D_j)]=\mathbb E_G[Te^{-S_n}]$.
- (b) $\varphi=\mathbb E[T\mid D]$ is feasible. For any feasible $\varphi$: $\mathbb E[\varphi e^{-S}]\ge e^{-s_{\beta+\eta}}\mathbb E[\varphi\mathbb 1\{S\le s_{\beta+\eta}\}]\ge e^{-s_{\beta+\eta}}(1-\beta-P(S>s_{\beta+\eta}))\ge e^{-s_{\beta+\eta}}\eta$, since $P(S>s_q)\le1-q$.
- (c) $T_{\lambda^*}$ rejects iff $S_n\ge\ln(1/\alpha)$. Mixtures of e-values are e-values. The regret bound is Cover & Ordentlich (1996) with the Dirichlet$(\frac12,\frac12)$ prior: $\ln(\max_\lambda W_\lambda/W_{\rm mix})\le\ln\big(\Gamma(\frac12)\Gamma(n+1)/\Gamma(n+\frac12)\big)\le\frac12\ln(n+1)+\ln2$ (numerically $1.83\le1.98$, $2.43\le2.56$, $2.88\le3.00$ nats at $n=12,41,100$) **[FLAG 7: quoted, not re-derived; checked numerically]**.
- (d) Combine (b) and (c). For constant gain, $S_n$ is deterministic and $A_\beta=(1-\beta)e^{-S_n}$. $\square$

**Interpretation.** For heterogeneous nonnegative gains, the exact repository-level budget is the $\beta$-quantile of $\sum_j\log_2(1+g_j)$ minus $\log_2\frac1\delta$, uniformly over all certifiers, to within $O(\log n)$ bits. The first-order rate is $n\,\mathbb E_G\log_2(1+\lambda^*D)=n\,K_{\inf}(G,0)/\ln2$, where $K_{\inf}$ is the KL projection of $G$ onto the null (Honda & Takemura). A positive mean gain is not enough: what is certifiable is the log-growth $\mathbb E\log_2(1+g)$, which penalizes small and uneven gains.

**Remark B.4.1 (binary outcomes).** With single-run binary outcomes, let $g_E$ be the latent per-environment gain; for example, $A$ solves a fraction $g_E$ of the environment's tasks and $B$ none, with the symmetric construction for $g_E<0$ and $g_E=-1$ meaning that $A$ fails and $B$ solves everything. The change of measure (a) holds on the joint (latent, observation) space with $S_n=\sum_j\ln(1+\lambda^*g_{E_j})$, so the converse (b) holds verbatim for binary outcomes. Achievability uses observed $D_j$, and $\mathbb E\ln(1+D_j)\le\ln(1+g_{E_j})$ by Jensen's inequality, so within-environment noise costs power but not validity.

**Numerical check** (`sim2a_iid_gains.csv`, `sim2a_exact_checks.csv`; exact enumeration over count vectors).
- The setup has six gain laws (constant 0.5; two-point $\{0,1\}$; a SWE-like profile $\{0,0.05,0.15,0.5\}$ w.p. $\{0.3,0.3,0.3,0.1\}$ with mean gain $0.11$; skewed $\{0.1,0.9\}$; two mixed-sign laws, one with $\lambda^*=0.751$), $n\in\{12,41,100\}$ and $\beta\in\{0.5,0.2\}$.
- For every $G$, $F^*_G$ has mass $1$ and mean $0$ (up to $5\times10^{-11}$).
- The change-of-measure identity $P_{F^*}(R\cap\operatorname{supp}G^n)=\mathbb E_G[\mathbb 1_Re^{-S_n}]$ holds to $2\times10^{-17}$, and the product test's false-certification rate under $F^*_G$ never exceeds $\alpha$ ($b\in\{0,2,4,8\}$).
- Gap between the all-certifier converse and the product certificate: $0.32$–$3.44$ bits overall, $0.96$–$3.44$ bits for non-constant $G$. It grows slowly with $n$ (two-point law: $2.01$, $2.23$, $3.16$ bits at $n=12,41,100$) and never exceeds the bound in (d).
- The universal mixture lost at most $3.35$ bits against the oracle-$\lambda^*$ product, within the bound $\frac12\log_2(n+1)+1$ in every row.
- *SWE-like profile at $n=12$:* even at $b=0$, no certifier of any form has median power. The converse budget is $-1.23$ bits; product $-2.70$. At $n=41$ the converse allows $3.14$ bits and the product $1.37$.

### B.5 Pointwise budget for monotone permutation-invariant tests

For $d\in[0,1]^n$, let $U(d)=\{x:x_{(i)}\ge d_{(i)}\ \forall i\}$, the order-statistic upper set.

**Theorem B.5.**

(a) A deterministic, coordinatewise nondecreasing, permutation-invariant, $D$-measurable test that is valid at level $\alpha$ and certifies at $d$ satisfies $\alpha\ge\alpha^*(d):=\sup_{F\in H_0}F^{\otimes n}(U(d))$. The test $\mathbb 1_{U(d)}$ belongs to this class and has level exactly $\alpha^*(d)$, so the bound is attained by a test tuned to $d$.

(b) The supremum may be restricted to laws supported on $\{-1\}\cup\{\text{distinct values of }d\}$, giving a finite-dimensional program.

(c) $\displaystyle\sum_j\log_2(1+d_j)\ \le\ \log_2\frac1{\alpha^*(d)}\ \le\ \sum_j\log_2(1+d_j)+\Gamma^*(d)$, where, with $a_j=\log_2(1+d_{(j)})$ sorted and $\mathcal B$ ranging over partitions of $\{1,\dots,n\}$ into consecutive blocks,
$$\Gamma^*(d)=\min_{\mathcal B}\Big[\sum_{B\in\mathcal B}\sum_{j\in B}(a_{\max B}-a_j)+\log_2\frac{n^n}{n!}-\sum_{B}\log_2\frac{|B|^{|B|}}{|B|!}\Big].$$
In particular, $\Gamma^*(d)\le n\log_2(1+\max_jd_j)-\sum_j\log_2(1+d_j)$ (one block: Thm B.1(iii)), and $\Gamma^*(d)=0$ for constant $d$. If $d$ has $r$ distinct values with multiplicities $k_v$, then $\Gamma^*(d)\le\frac12\sum_v\log_2(2\pi k_v)-\frac12\log_2(2\pi n)+\sum_v\frac1{12k_v\ln2}$ (Stirling–Robbins).

*Proof.*
- (a) A test in the class that certifies at $d$ certifies at every $x$ with $x\ge\sigma(d)$ coordinatewise for some permutation $\sigma$, i.e. on $U(d)$. Conversely, $U(d)$ is an up-set and permutation-invariant.
- (b) Round each atom of $F$ down to the nearest grid value (or to $-1$). This lowers the mean, keeps $F\in H_0$, and leaves every count $\#\{X\ge d_{(i)}\}$ unchanged.
- (c) *Lower bound.* $U(d)\subseteq\{\prod_j(1+x_j)\ge\prod_j(1+d_j)\}$ because all factors are nonnegative; then apply Markov.
- (c) *Upper bound.* $U(d)\supseteq U(d')$ for $d'\ge d$. Round each block up to its maximum. Take $F$ with atoms $w_v=k'_v/(n(1+v))$ at the block values and the remaining mass at $-1$; this law has mean $0$. The probability of the exact type class of $d'$ is $\frac{n!}{\prod k'_v!}\prod_v(k'_v/n)^{k'_v}\prod_j(1+d'_j)^{-1}$. Take $-\log_2$; the block decomposition is additive, so the minimum is found by an $O(n^2)$ dynamic program. $\square$

**Proposition B.5.1 (separating example: no characterization without monotonicity).** The test $\mathbb 1\{D=d\}$ (exact pattern) is $D$-measurable and valid at level $\sup_{F\in H_0}\prod_jF(\{d_j\})=\prod_v(k_v/n)^{k_v}\prod_j(1+d_j)^{-1}$; the maximum is at $w_v=k_v/(n(1+v))$. For distinct values this is $n^{-n}\prod_j(1+d_j)^{-1}$, i.e. $n\log_2n$ bits **more** than the product certificate. Its permutation-invariant version costs $\log_2(n^n/n!)\approx1.44n$ bits more. Both tests have zero power against every continuous alternative. Hence:
- the "exact budget at a single observation" is meaningful only within a regularity class, here monotone and permutation-invariant (Thm B.5);
- the alternative-based formulation (Thm B.4) is free of this pathology.

**Numerical check** (`sim2b_pointwise_monotone.csv`, $n=12$; exact DP for $F^{\otimes n}(U(d))$, Nelder–Mead with 12 starts).
- $\alpha^*(d)$ equals $\prod(1+d)^{-1}$ for constant $d$.
- For 10 non-constant $d$ (structured cases and Beta(1.2,3) draws), the excess of the tuned monotone test over the product certificate was $0.94$–$1.63$ bits, always below $\Gamma^*(d)$ ($1.38$–$3.90$ bits). For $d=(1,0,\dots,0)$: $\alpha^*=2^{-1.94}$ against $2^{-1}$ for the product.
- The v2 converse cap $n\log_2(1+\max d)$ exceeded the true monotone budget $\log_2(1/\alpha^*(d))$ by $1.71$–$10.06$ bits in the non-constant cases.

So FLAG 3 is answered as follows. The product's $\sum\log_2(1+d_j)$ is not exactly optimal pointwise, but no monotone permutation-invariant test can beat it by more than $\Gamma^*(d)$ (at most $3.9$ bits at $n=12$ in our cases), and by more than $O(\log n)$ against i.i.d. alternatives (Thm B.4).

### B.6 Binary single-run outcomes: tightened converse (FLAG 4)

**Proposition B.6.** Under Model C with binary outcomes and cluster size $m$, let $T$ be coordinatewise nondecreasing and $D$-measurable, valid at level $\alpha$, and suppose it certifies at $\varepsilon\mathbf 1$ with probability $\gamma$. Then $\alpha\ge\gamma\,c_m(\varepsilon)^n$, where
$$c_m(\varepsilon)=\max_{g\in[\varepsilon,1]}\frac{\Pr(\mathrm{Bin}(m,g)\ge\lceil\varepsilon m\rceil)}{1+g}\ \ge\ \sup_{\eta\in(0,1)}\frac{1-\eta}{1+\varepsilon+\sqrt{\ln(1/\eta)/(2m)}}.$$
So the loss relative to the fractional-score converse is at most $\log_2\frac{1+\varepsilon+\sqrt{\ln(1/\eta)/(2m)}}{(1+\varepsilon)(1-\eta)}$ bits per environment, which tends to $0$ as $m\to\infty$. At $\varepsilon=1$, $c_m(1)=\frac12$ exactly, so Prop. 1 and the $7.68$-bit limit are exact with binary outcomes.

*Proof.* Use two environment types.
- Type $+$, with probability $1/(1+g)$: $B$ fails every task, and $A$ solves a fraction $g$ of the environment's task distribution. Given the type, outcomes are binary and i.i.d.
- Type $-$: $A$ fails and $B$ solves every task.

Then $\Delta_{\rm env}=g/(1+g)-g/(1+g)=0$. On the event "all environments are $+$ and $\bar A_j\ge\varepsilon$", we have $D\ge\varepsilon\mathbf 1$, and a monotone $T$ certifies with probability $\ge\gamma$. Optimize over $g$. The lower bound on $c_m$ follows from Hoeffding's inequality at $g=\varepsilon+\sqrt{\ln(1/\eta)/(2m)}$. $\square$

In the **minimax** formulation (Cor. A.8, Thm B.4 with Remark B.4.1), no binary correction is needed.

*Numbers* (`sim2c_binary_converse.csv`, $n=12$). The total loss is $1.92$, $2.33$ and $2.32$ bits at $m=42$ for $\varepsilon=0.5$, $0.25$ and $0.1$; at $m=500$ it is $0.73$, $0.78$ and $0.66$; and it is $0$ at $\varepsilon=1$ for all $m$.

---

## §C Maurer–Pontil, Theorem 10: verification (FLAG 1)

**Statement in the primary source.** Maurer & Pontil (2009, arXiv:0907.3740), Theorem 10: for $n\ge2$ and independent $X_i\in[0,1]$, writing $\mathbb EV_n$ for the expectation of the unbiased sample variance,
$$\text{(3)}\ \Pr\Big(\sqrt{\mathbb EV_n}>\sqrt{V_n}+\sqrt{\tfrac{2\ln1/\delta}{n-1}}\Big)\le\delta,\qquad \text{(4)}\ \Pr\Big(\sqrt{V_n}>\sqrt{\mathbb EV_n}+\sqrt{\tfrac{2\ln1/\delta}{n-1}}\Big)\le\delta.$$
Equation (4) is the upper deviation used in Thm A.1(c), with the same constant ($2$ under the root, denominator $n-1$). The theorem is one-sided at each level $\delta$, as v2 assumed.

**Re-derivation of (4).**
1. Set $Z=nV_n$. For any $k$ and $y\in[0,1]$, $Z(X)-Z(X_{y,k})\le\frac1{n-1}\sum_j(X_k-X_j)^2\le1$.
2. Corollary 9, which follows from Lemma 8, $\mathbb E_X[\mathbb E_Y(X-Y)^2]^2\le\frac12\mathbb E(X-Y)^2$ for i.i.d. $X,Y$ on an interval of length 1, gives $\sum_k(Z-\inf_yZ(X_{y,k}))^2\le\frac n{n-1}Z$. So $Z$ is self-bounding with $a=n/(n-1)\ge1$.
3. The upper tail of the self-bounding inequality (Maurer 2006, Thm 13; M&P Thm 7) gives $\Pr(Z-\mathbb EZ>t)\le\exp(-t^2/(2a\mathbb EZ+at))$. With $t=ns$ this becomes $\Pr(V_n-\mathbb EV_n>s)\le\exp(-(n-1)s^2/(2\mathbb EV_n+s))$, which is eq. (6).
4. Solve $(n-1)s^2=L(2v+s)$ with $L=\ln(1/\delta)$ and $v=\mathbb EV_n$: $s\le\sqrt{2vL/(n-1)}+L/(n-1)$. Hence $V_n\le(\sqrt v+\sqrt{L/(2(n-1))})^2+L/(2(n-1))$.
5. By $\sqrt{a+b}\le\sqrt a+\sqrt b$, $\sqrt{V_n}\le\sqrt v+2\sqrt{L/(2(n-1))}=\sqrt v+\sqrt{2L/(n-1)}$.

The constant is confirmed.

**Application in Thm A.1(c).** The $Z_j(h^\star)\in[0,1]$ are i.i.d., so $\mathbb EV_n=s^2=\mathrm{Var}(Z(h^\star))$, and with probability $\ge1-\beta$, $\sqrt{V_n}\le s+\sqrt{2\ln(1/\beta)/(n-1)}$. Substituting:
$$\sqrt{2V_nL^\star/n}\le s\sqrt{2L^\star/n}+2\sqrt{L^\star\ln(1/\beta)}/\sqrt{n(n-1)}.$$
This is the third term of (A.3). I re-checked the Bernstein lower tail for $\bar Z$ (with $X=\mu-Z\le1$), the identity $s\sqrt{2/n}=\sqrt{2\sigma^2D_{\rm eff}/N}$, and the probability accounting $1-\delta-2\beta$. **Thm A.1(c) is correct as stated; no switch to another variance bound is needed.** For the paired version on $D\in[-1,1]$, apply (4) to $(1+D)/2$; the deviation of $\sqrt{V_n(D)}$ is then $2\sqrt{2\ln(1/\beta)/(n-1)}$.

**Numerical check** (`sim3_*.csv`).
- *Eq. (3) and (4).* Eight laws (Bernoulli $0.5/0.1/0.02$, uniform, Beta$(\frac12,\frac12)$, Beta$(2,5)$, a three-point law, a point mass), $n\in\{2,3,5,12,41,200\}$, $\beta\in\{0.1,0.05,0.01\}$, $2\times10^5$ replications each: **zero** exceedances of either (3) or (4) in all 144 settings. The empirical $(1-\beta)$-quantile of $\sqrt{V_n}-\sigma$ was at most $0.32$ times the radius, so the bound is valid and conservative by about a factor of 3.
- *Ingredients.* The Lemma 8 polynomial identity $g(X,Y)+g(Y,X)=(X-Y+1)(Y-X+1)(Y-X)^2$ holds to $9\times10^{-13}$ at $10^6$ random points. Corollary 9 and self-bounding conditions (1)–(2) with $a=n/(n-1)$ were never violated (to $5\times10^{-16}$) on $2\times10^4$ random samples.
- *Power bound (A.3).* At a fixed comparator, the failure rate was at most $4.3\times10^{-4}$ against the allowed $2\beta\ge0.1$ (48 settings), and EB miscoverage was at most $4.5\times10^{-5}$.

---

## §D The sealed-holdout objection

**Protocols.**
- *Holdout $\mathsf H_\phi$*: a pre-registered random subset of $\phi N$ tasks is sealed. Search and selection use the other $(1-\phi)N$ tasks, and the selected system is certified on the sealed part at 0 bits (Thm C.3 with $r=1$).
- *Full sample $\mathsf F_b$*: search, selection and certification on all $N$ tasks. The selected system is charged its description length $b$ under a pre-registered prior.

The certificate is the paper's paired sign certificate: a conditional exact binomial test of $\theta=p_{10}/(p_{10}+p_{01})>\frac12$ at level $\alpha/2$, the sign component of the post hoc McNemar certificate. Write $c=\log_2(2/\delta)$, which is $5.32$ at $\delta=0.05$.

**D.0 (validity regime).** $\mathsf H_\phi$ is valid for any search, including undeclared, human-in-the-loop or LLM-driven search; it needs only the seal. $\mathsf F_b$ is valid only if the search's output is charged under a prior fixed in advance. **When no prior is credibly pre-registered ($b=\infty$), the holdout is the only valid option.** Everything below compares power when both are valid.

### D.1 Clean-wins regime (exact)

**Theorem D.1.** Under Model T with binary outcomes, suppose $n_{01}=0$.
- (a) $\mathsf F_b$ certifies iff $n_{10}\ge k_F=\lceil b+c\rceil$ (for non-integer $b+c$), and $\mathsf H_\phi$ certifies iff $n^H_{10}\ge k_H=\lceil c\rceil$.
- (b) *Conditional on the data* and over the random seal, $n^H_{10}\sim\mathrm{Hyp}(N,n_{10},\phi N)$. So $\mathsf F_b$ certifies surely when $n_{10}\ge k_F$, while $\mathsf H_\phi$ certifies with probability $\Pr(\mathrm{Hyp}\ge k_H)<1$. Only on data sets with $k_H\le n_{10}<k_F$ can the holdout certify while the full sample does not.
- (c) *Power*, with $p_{01}=0$ and $p_{10}=p$: $P_F=\Pr(\mathrm{Bin}(N,p)\ge k_F)$ and $P_H=\Pr(\mathrm{Bin}(\phi N,p)\ge k_H)$. In the Poisson limit ($Np=\lambda$), power $1-\beta$ needs $\lambda\ge G_{k_F}^{-1}(1-\beta)$ for $\mathsf F_b$ and $\lambda\ge G_{k_H}^{-1}(1-\beta)/\phi$ for $\mathsf H_\phi$, where $G_k$ is the Gamma$(k,1)$ CDF. Hence $\mathsf F_b$ is at least as powerful at power $1-\beta$ iff
$$\lceil b+c\rceil\ \le\ k^*(\phi,\beta):=\max\{k:\ G_k^{-1}(1-\beta)\le G_{\lceil c\rceil}^{-1}(1-\beta)/\phi\},$$
i.e. $b\le k^*-c$. To first order $k^*\approx\lceil c\rceil/\phi$, so $b^*\approx\lceil c\rceil/\phi-c$.

*Proof.*
- (a) With $n_{01}=0$, the conditional test at level $\alpha/2$ rejects iff $2^{-n_{10}}\le\alpha/2$; this is the clean-wins rule of the coding study.
- (b) Exchangeability of a uniformly random seal.
- (c) $\Pr(\mathrm{Poi}(\lambda)\ge k)=G_k(\lambda)$, and thinning gives $n^H_{10}\sim\mathrm{Poi}(\phi\lambda)$. $\square$

*Values* (`sim4a_breakeven_formulas.csv`, `sim4b_exact_breakeven.csv`).
- At $\phi=\frac12$: $b^*=5.68$ bits ($\beta=\frac12$), $6.68$ ($\beta=0.2$) and $7.68$ ($\beta=0.1$).
- At $\phi=0.3$: $b^*=13.68$, $16.68$ and $18.68$ bits.
- Exact binomial computations at $N=541$, $2000$ and $10^4$ with $p_{01}=0$ reproduce the Poisson values exactly.

*Coding-study geometry* ($N=541$, $\phi N=268$; `sim4c_*.csv`).
- At the structured price of 3.585 bits, the full sample needs $k_F=9$ clean wins and the holdout 6 in its 268 tasks. The clean-win rate for 50% power is $1.60\%$ (full) against $2.11\%$ (holdout); for 80% power, $2.10\%$ against $2.93\%$. The full sample wins.
- With exactly 9 clean wins in the pool, the full sample certifies, while the holdout certifies in only $24.3\%$ of random seals; it needs $n_{10}\ge12$ for more than half the seals.
- At the LM-text price of 331 bits, the full sample needs 337 clean wins, a clean-win rate of $62\%$ for 50% power, against $2.1\%$ for the holdout. The holdout wins by a factor of 29.

This is the clean-wins rule $n_{10}\ge\lceil b+\log_2(2/\delta)\rceil$ in break-even form: each bit costs one clean win in the full sample, while sealing a fraction $1-\phi$ of the data divides the expected clean wins by $1/\phi$.

### D.2 Gaussian regime (asymptotically exact, $N$-free)

**Theorem D.2.** Fix the selected system, with $p_{10}+p_{01}=p_d>0$ fixed, and consider local alternatives $\Delta=\theta\sqrt{p_d/N}$. For any exact one-sided level-$a$ test whose standardized statistic is asymptotically $N(\theta,1)$, such as the conditional sign test or McNemar's test, the asymptotic powers are $\bar\Phi(z_{\alpha}-\theta)$ for $\mathsf F_b$ and $\bar\Phi(z_\delta-\sqrt\phi\,\theta)$ for $\mathsf H_\phi$, with the holdout's selection assumed correct. At the alternative where $\mathsf H_\phi$ has power $1-\beta$, $\mathsf F_b$ is at least as powerful iff
$$b\ \le\ b^*_G(\phi,\beta):=\log_2\frac{\delta}{\bar\Phi\big((z_\delta+z_\beta)/\sqrt\phi-z_\beta\big)}.$$
For the paper's $\alpha/2$ sign test, replace $\delta$ by $\delta/2$. The break-even does not depend on $N$. For large $b$, using $z_{\delta2^{-b}}\sim\sqrt{2b\ln2}$, it behaves like $b^*_G\approx\big((z_\delta+z_\beta)/\sqrt\phi-z_\beta\big)^2/(2\ln2)$.

*Proof.* The holdout has power $1-\beta$ at $\sqrt\phi\,\theta=z_\delta+z_\beta$. The full sample has power $\ge1-\beta$ there iff $z_{\delta2^{-b}}\le\theta-z_\beta$; solve for $b$. $\square$

*Values*.
- $b^*_G(\frac12,\beta)=2.32/3.74/4.55$ bits for $\beta=0.5/0.2/0.1$; with $\delta/2$, $3.17/4.79/5.71$.
- $b^*_G(0.3,\beta)=5.23/8.85/11.00$; $b^*_G(0.2,\frac12)=8.73$.
- The median-power value $2.32$ is the limit of the exact-tail break-evens of Prop. `prop:split`: recomputed here as $2.716$, $2.504$, $2.414$, $2.363$ and $2.334$ bits at $N=100$, $500$, $2000$, $10^4$ and $10^5$ (`sim4e_propsplit_convergence.csv`). The Chernoff-kl value $4.32$ overstates it because $\sqrt{2\ln(1/\alpha)}$ is not the Gaussian quantile.
- *Exact finite-$N$ check* (conditional sign test at $\alpha/2$, $\phi=268/541$, $\beta=\frac12$): with $p_{01}=0.15$, $b^*=3.56$ ($N=541$), $3.39$ ($2000$) and $3.31$ ($10^4$), converging to $3.22$. With $p_{01}=0$ it equals the clean-wins value $5.68$ at every $N$.

### D.3 When the holdout is strictly better

**Proposition D.3 (unified break-even in $b$, $N$, $\phi$).** Let $\tau_F(b;N)$ and $\tau_H(\phi;N)$ be the minimal gains at which $\mathsf F_b$ and $\mathsf H_\phi$ (with correct selection) reach power $1-\beta$, and let $b^*(\phi,N,\beta)=\sup\{b:\tau_F(b;N)\le\tau_H(\phi;N)\}$.

(i) The two limits below are proved (Thms D.1–D.2); in all 48 exact finite-$N$ cases computed, $b^*$ lay between them. Which end applies is set by the expected number of losses $Np_{01}$: $b^*\to b^*_G(\phi,\beta;\delta/2)$ when $Np_{01}\to\infty$, and $b^*=k^*(\phi,\beta)-c$ when $p_{01}=0$. Its dependence on $N$ enters **only** through $Np_{01}$, through the holdout's selection reliability, and through $\ln(2\sqrt N)$ if PAC-Bayes-kl is used (the 9–11-bit artifact).

(ii) Let $\pi_{\rm sel}$ be the probability that the holdout's search on $(1-\phi)N$ tasks selects the target system. The **holdout is strictly more powerful** at gain $\Delta$ iff $\pi_{\rm sel}P_H(\Delta)+(1-\pi_{\rm sel})P_H^{\rm other}(\Delta)>P_F(\Delta;b)$. A sufficient condition is $b>b^*(\phi,N,\beta)$ together with $\pi_{\rm sel}(1-\beta)>P_F(\tau_H;b)$. In particular, whenever $b$ is so large that $P_F\approx0$ (LM-text prices of 95–406 bits against $b^*\in[2.3,5.7]$ at $\phi=\frac12$), the holdout is strictly better as soon as it selects reliably.

(iii) Conversely, $\mathsf F_b$ is at least as powerful whenever $b\le b^*$ and $\pi_{\rm sel}\le1$. When the holdout's selection is lossy, the full sample's advantage grows (Prop. C.4 in guarantee terms).

(iv) The hedge $\max\{L_F(\delta/2),L_H(\delta/2)\}$ costs one extra clean win in each protocol: $k'_F=\lceil b+1+c\rceil$ and $k'_H=\lceil c+1\rceil=7$. It is the recommended default when $b$ is within about one bit of $b^*$.

*Proof.* (i) follows from Thms D.1–D.2 and the exact computations. (ii) and (iii): decompose the holdout's power by whether its selection is correct. $\square$

*Simulation with selection* (`sim4d_*.csv`). Twelve knob configurations ($b=\log_212=3.585$), the best with $(p_{10},p_{01})=(0.030,0.002)$ and eleven others with $(0.012,0.006)$; $N=541$, $\phi N=268$, $2\times10^4$ replications.
- At the base rates, full-sample bound-maximization certifies with probability $0.851$, against $0.527$ for the holdout ($\pi_{\rm sel}=0.763$).
- Charging the same configuration its LM-text price (331 bits), the full sample certifies with probability $0.000$ at every gain scale, while the holdout reaches $0.935$ at twice the base rates.

**Answer to the objection.**
- A sealed holdout is preferable exactly when the prior does not compress the search: $b>b^*$, where $b^*$ is about $2.3$–$5.7$ bits at $\phi=\frac12$ ($5.2$–$13.7$ at $\phi=0.3$), and the search's choice is stable on $(1-\phi)N$ tasks. It is also the only option when no prior was fixed in advance.
- With a pre-registered structured prior of a few bits (3.585 in the coding study), the full sample is more powerful. The guarantee version (Prop. C.4) says the same once the selection code is in the prior.
- The coding study's outcome is consistent with this: the 3B repair configuration was certified on the full pool at 3.585 bits but not on the 268-task holdout, which had 5 clean wins and needed 6.

---

## §E Validation index

| Script | Output | What it checks |
|---|---|---|
| `sim1_needle_bn.py` | `sim1_thresholds.csv`, `sim1_mc.csv`, `sim1_rate_swe.csv` | Thm A.5 converse vs product/kl/EB/Šidák thresholds; equality case of (A.6); rate table on SWE-bench geometry |
| `sim2_heterogeneous.py` | `sim2a_iid_gains.csv`, `sim2a_exact_checks.csv`, `sim2b_pointwise_monotone.csv`, `sim2c_binary_converse.csv` | Lemma B.3 ($F^*_G\in H_0$), change-of-measure identity, Thm B.4 bounds and gaps, universal-mixture regret, Thm B.5 sandwich, Prop. B.6 |
| `sim3_maurer_pontil.py` | `sim3_mp_thm10.csv`, `sim3_A3_power.csv`, `sim3_thm10_ingredients.csv` | M&P Thm 10 (3)–(4), Lemma 8/Cor 9/self-bounding conditions, power bound (A.3) |
| `sim4_holdout.py` | `sim4a_breakeven_formulas.csv`, `sim4b_exact_breakeven.csv`, `sim4c_cleanwins_coding.csv`, `sim4c_conditional_holdout.csv`, `sim4d_selection_structured_vs_LM.csv`, `sim4e_propsplit_convergence.csv` | Thms D.1–D.2 closed forms vs exact finite-$N$ power; coding-study clean-wins geometry; selection regime; Prop. split exact-tail values converge to $b^*_G$ |

## §F Steps I am not fully confident in

1. **[FLAG 5]** *Thm A.5 and Cor. A.7 are minimax/needle-averaged statements.* They show that every certifier must pay $b/n$ on *some* instance, not on every data set. The per-observation analogue for arbitrary certifiers is false (Prop. B.5.1 shows that tests tuned to exact patterns escape it). The paper should say "minimax over Model C" when citing them.
2. **[FLAG 6]** *Theorem B.4(d), $O(\log n)$ gap.* This uses Berry–Esseen for the quantiles of $S_n$ and is asymptotic; the constant depends on $v$, the third absolute moment and $\beta$. The finite-$n$ statement that is fully proved is the explicit $\min_\eta$ bound, which is computable and was checked numerically.
3. **[FLAG 7]** *Universal-mixture regret* $\frac12\log_2(n+1)+1$ bits. Quoted from Cover & Ordentlich (1996) for two-asset portfolios with a Dirichlet$(\frac12,\frac12)$ mixture, not re-derived here; it held in all 36 numerical rows.
4. *Theorem B.5, numerical $\alpha^*(d)$.* Obtained by local optimization (Nelder–Mead, 12 starts) of a non-convex program. The reported excess is an upper estimate if the optimizer missed the global maximum, but it is rigorously sandwiched between $0$ and $\Gamma^*(d)$.
5. *Lemma B.3 at $\lambda^*=1$* requires $G(\{-1\})=0$. When $G$ has an atom at $-1$, $\lambda^*<1$ automatically and the interior case applies.
6. *Theorem D.2* is asymptotic: local alternatives, fixed $p_d>0$, holdout selection assumed correct. Finite-$N$ break-evens were computed exactly but only for the conditional sign test, and only at $N\in\{541,2000,10^4\}$, $p_{01}\in\{0,0.01,0.05,0.15\}$ and $\phi\in\{0.3,0.495\}$.
7. *Theorem D.1* treats the selected system as identical in both protocols. In the coding study this held in all five runs, but it is an assumption in general; Prop. D.3(ii) accounts for it only through $\pi_{\rm sel}$.
8. *Maurer (2006), Thm 13* (the self-bounding upper tail) is used as quoted by M&P; I checked that it agrees with the weakly self-bounding upper tail of Boucheron–Lugosi–Massart at $b=0$ but did not re-prove it from scratch.
