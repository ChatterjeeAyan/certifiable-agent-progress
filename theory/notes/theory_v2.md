# Theory v2: clustered rates, a sharp repository-level limit, and certification-aware search

*Companion to "How much of agent-benchmark progress is certifiable?" (ICML 2027 submission). Extends `theory.md` (A.1–A.6). Notation, Model C, Model T, Assumptions A1–A3, Lemmas 1–3 and Theorems 1–6 are as in `theory.md`. All numbers below are produced by `certlib_v2.py` and the `sim*_*.py` scripts and are stored in `sim_v2_out/`.*

**Confidence flags** are marked **[FLAG]** inline and collected in §E.

---

## §0 Summary of new results

| Result | Statement (informal) | Status |
|---|---|---|
| Thm A.1 | Variance-adaptive certificates for the two-level design. The task-level width is $\sqrt{2\sigma^2(1-\rho)L/N}$; the environment-level width is $\sqrt{2\sigma^2 D_{\rm eff}L/N}+O(L/n)$, with $D_{\rm eff}=1+(m-1)\rho$ and $L=b\ln2+\ln(2/\delta)$. Both are valid under adaptive selection, with explicit power statements. | proved |
| Thm A.2 | Minimax lower bound for $\mu_{\rm env}$: no $\delta$-valid certifier has average power $1-\beta$ over $2^k$ needles unless $\varepsilon^2\ge\sigma^2D_{\rm eff}\ln(1+4\cdot2^k(1-\beta-\delta)^2)/(C_pN)$, with $C_{1/2}=2$ and $C_p=3$. | proved; constants checked numerically |
| Thm A.3 | Matching task-level lower bound, with $\sigma^2(1-\rho)$ in place of $p(1-p)$. | proved |
| Cor A.4 | Rate $\Theta(\sqrt{\sigma^2D_{\rm eff}b/N}+b/n)$ for Occam-type environment-level certifiers, with explicit upper/lower constants. Adding tasks helps only until $m\approx(1-\rho)/\rho$; the $b/n$ term responds only to environments. | proved for the stated class; additive term open for general certifiers |
| Thm B.1 | The product (Kelly) certificate is valid, top-monotone and attains $b\le n-\log_2(1/\delta)$ with equality. For constant per-environment gain $\varepsilon$, the exact certifiable budget over **all** $D$-measurable certificates is $n\log_2(1+\varepsilon)-\log_2(1/\delta)$. "All gains positive" alone never suffices. | proved; checked by Monte Carlo |
| Thm C.1 | Bound-maximizing selection: validity plus oracle inequalities, both against a fixed comparator and uniformly over a data-dependent visited set. | proved |
| Cor C.2 | Hierarchical prior (knob grid + LM-likelihood diff + ladder-transcript code). The cost is within $\log_2(1/\lambda_i)$ bits of the best component. Bertran et al.'s Cor. 2–4 are special cases. | proved |
| Thm C.3, Prop C.4 | Split certification with a prior that depends on the search split is valid. In guarantee terms, full-sample bound-maximization dominates every split once the selection code is in the prior. If a split is mandated, the guarantee-optimal fraction is $\rho^*=A_2^{2/3}/(A_1^{2/3}+A_2^{2/3})$. | proved; simulation |

---

## §A Two-level (environment × task) rates

### A.0 Setting

We work in Model C with equal cluster sizes $m_j\equiv m$ (Model $C_m$): environments $E_1,\dots,E_n$ i.i.d. from $\mathcal D$; given $E_j$, tasks $T_{j1},\dots,T_{jm}$ i.i.d. from $T_{E_j}$; seeds independent. $N=nm$. For a system $h$, define

- the between-environment variance $\tau^2(h)=\mathrm{Var}(\mu_E(h))$;
- the conditional variance $v_E(h)=\mathrm{Var}(Y\mid E)$, with mean $\sigma_w^2(h)=\mathbb E\,v_E(h)$;
- the total variance $\sigma^2(h)=\tau^2+\sigma_w^2=\mathrm{Var}(Y)$;
- the intra-environment correlation $\rho(h)=\tau^2/\sigma^2$;
- the design effect $D_{\rm eff}(h)=1+(m-1)\rho(h)$.

Then
$$\mathrm{Var}(Z_j(h))=\tau^2+\frac{\sigma_w^2}{m}=\frac{\sigma^2 D_{\rm eff}}{m},\qquad \mathrm{Var}(\bar Z)=\frac{\sigma^2D_{\rm eff}}{N}.\tag{A.0}$$
For the task-level estimand, which is conditional on the environments, the relevant variance is the realized within-variance $\bar\sigma_w^2(h)=\frac1n\sum_j v_{E_j}(h)$, whose expectation is $\sigma_w^2=\sigma^2(1-\rho)$. Its "design effect" relative to i.i.d. sampling is therefore $1-\rho\le1$.

Throughout, $\alpha_h=\delta\pi(h)$ and $L_h=\ln(2/\alpha_h)=b(h)\ln2+\ln(2/\delta)$.

### A.1 Upper bounds

**Theorem A.1 (variance-adaptive two-level certificates).** Assume Model $C_m$ and A1–A2.

(a) *Task level, with $m\ge2$.* For each cluster $j$ and $k\le\lfloor m/2\rfloor$, let $W_{jk}(h)=\tfrac12\big(Y_{j,2k-1}(h)-Y_{j,2k}(h)\big)^2\in[0,\tfrac12]$. Set $P=n\lfloor m/2\rfloor$, $w=(m/N)/\lfloor m/2\rfloor$, $\hat V_w(h)=w\sum_{j,k}W_{jk}(h)$, and
$$V^+(h)=\min\Big\{\hat V_w(h)+\tfrac w2\sqrt{P L_h/2},\ \tfrac14\Big\}.$$
With probability at least $1-\delta$ over tasks and seeds, conditionally on the environments, simultaneously for all $h$:
$$\mu_{\rm task}(h)\ \ge\ \hat p(h)-\sqrt{\frac{2V^+(h)L_h}{N}}-\frac{2L_h}{3N}.\tag{A.1}$$

(b) *Environment level* (Theorem 2, eq. (3) of `theory.md`, restated). With probability $\ge1-\delta$, for all $h$:
$$\mu_{\rm env}(h)\ \ge\ \bar Z(h)-\sqrt{\frac{2V_n(h)L_h}{n}}-\frac{7L_h}{3(n-1)}.\tag{A.2}$$

(c) *Power under bound-maximizing selection, environment level.* Let $\hat h\in\arg\max_h \mathrm{LCB}_{(A.2)}(h)$. For any data-independent $h^\star$ with $\mu^\star=\mu_{\rm env}(h^\star)$ and $\sigma^{\star2}D^\star_{\rm eff}=m\,\mathrm{Var}(Z(h^\star))$, and any $\beta\in(0,1)$, with probability $\ge1-\delta-2\beta$,
$$\mu_{\rm env}(\hat h)\ \ge\ \mathrm{LCB}(\hat h)\ \ge\ \mu^\star-\sqrt{\frac{2\sigma^{\star2}D^\star_{\rm eff}}{N}}\Big(\sqrt{L^\star}+\sqrt{\ln\tfrac1\beta}\Big)-\frac{2\sqrt{L^\star\ln(1/\beta)}}{\sqrt{n(n-1)}}-\frac{7L^\star}{3(n-1)}-\frac{2\ln(1/\beta)}{3n}.\tag{A.3}$$

(d) *Power, task level.* With $\hat h\in\arg\max_h\mathrm{LCB}_{(A.1)}(h)$, $m$ even, and $h^\star$ data-independent, with probability $\ge1-\delta-2\beta$ conditionally on the environments,
$$\mathrm{LCB}(\hat h)\ \ge\ \mu_{\rm task}(h^\star)-\sqrt{\frac{2\bar\sigma_w^{\star2}}{N}}\Big(\sqrt{L^\star}+\sqrt{\ln\tfrac1\beta}\Big)-\sqrt{\frac{2L^\star}{N}}\,\Big(\frac{\sqrt{L^\star}+\sqrt{\ln(1/\beta)}}{2\sqrt N}\Big)^{1/2}-\frac{2(L^\star+\ln(1/\beta))}{3N}.\tag{A.4}$$
The third term is $O(N^{-3/4})$.

*Proof.* (a) Fix $h$ and condition on the environments. Under A2, the $N$ scores $Y_{ji}(h)$ are independent, with means $\mu_{E_j}(h)$ and variances $v_{E_j}(h)$; their average variance is $\bar\sigma_w^2(h)$.

*Mean step.* $X_i=\mu_i-Y_i$ satisfies $X_i\le 1$, $\mathbb EX_i=0$ and $\mathrm{Var}X_i=v_i$. Bennett's moment bound gives $\mathbb E e^{\lambda X_i}\le\exp\{v_i(e^\lambda-1-\lambda)\}$ for $\lambda\ge0$, so $\sum_iX_i$ satisfies Bernstein's inequality $\Pr(\frac1N\sum X_i\ge t)\le\exp\{-Nt^2/(2\bar\sigma_w^2+2t/3)\}$. Solving $Nt^2=L(2\bar\sigma_w^2+2t/3)$ gives $t\le\sqrt{2\bar\sigma_w^2L/N}+2L/(3N)$. Hence, with probability $\ge1-\alpha_h/2$ (taking $L=L_h=\ln(2/\alpha_h)$),
$$\mu_{\rm task}(h)\ge\hat p(h)-\sqrt{2\bar\sigma_w^2(h)L_h/N}-2L_h/(3N).$$

*Variance step.* The pairs use disjoint tasks, so the $W_{jk}(h)$ are independent given the environments. Since $Y_{j,2k-1}$ and $Y_{j,2k}$ are i.i.d. given $E_j$, $\mathbb E[W_{jk}\mid E_j]=v_{E_j}(h)$. Hence $\mathbb E\hat V_w=\sum_j (m/N)v_{E_j}=\bar\sigma_w^2$ (the weights $w$ make each cluster's pair mean count $m/N$). Each summand $wW_{jk}$ lies in $[0,w/2]$. Hoeffding's inequality gives $\Pr\big(\bar\sigma_w^2>\hat V_w+\frac w2\sqrt{P\ln(2/\alpha_h)/2}\big)\le\alpha_h/2$. Finally, $\bar\sigma_w^2\le\frac14$ deterministically, because each $v_E\le\mu_E(1-\mu_E)\le\frac14$ for $[0,1]$-valued scores.

*Combination.* On the intersection of the two events (probability $\ge1-\alpha_h$), $\bar\sigma_w^2\le V^+$ and (A.1) holds. A union bound over $h$ with $\sum_h\alpha_h\le\delta$ completes the proof.

(b) This is Maurer & Pontil (2009, Thm 4) at level $\alpha_h$ applied to the i.i.d. $Z_j(h)$, followed by a union bound (Theorem 2 of `theory.md`).

(c) Bound-maximization gives $\mathrm{LCB}(\hat h)\ge\mathrm{LCB}(h^\star)$ deterministically. Write $s^2=\mathrm{Var}(Z(h^\star))$.

- Bernstein's lower tail for the i.i.d. $Z_j(h^\star)\in[0,1]$ gives $\bar Z(h^\star)\ge\mu^\star-\sqrt{2s^2\ln(1/\beta)/n}-2\ln(1/\beta)/(3n)$ with probability $\ge1-\beta$.
- Maurer & Pontil (2009, Thm 10) gives $\sqrt{V_n}\le s+\sqrt{2\ln(1/\beta)/(n-1)}$ with probability $\ge1-\beta$. **[FLAG 1]**
- Substituting both into (A.2) at $h^\star$, and using $s\sqrt{2/n}=\sqrt{2\sigma^{\star2}D^\star_{\rm eff}/N}$ from (A.0), gives (A.3).
- The first inequality in (A.3) is validity (b).

(d) The argument is identical. Use the Bernstein lower tail of $\hat p(h^\star)$ with the average variance $\bar\sigma_w^{\star2}$, and Hoeffding's upper tail $\hat V_w\le\bar\sigma_w^2+\frac1{2\sqrt N}\sqrt{\ln(1/\beta)}$; for even $m$, $\frac w2\sqrt{P/2}=\frac1{2\sqrt N}$. Then $V^+\le\bar\sigma_w^2+r$ with $r=(\sqrt{L^\star}+\sqrt{\ln(1/\beta)})/(2\sqrt N)$, and $\sqrt{a+r}\le\sqrt a+\sqrt r$. $\square$

**Remark A.1 (what is new in A.1).** Display (A.2) itself is in `theory.md`. The new content is:
- the task-level certificate (A.1), which conditions the between-environment variance away (design effect $1-\rho$);
- the explicit power statements (A.3)–(A.4) under **bound-maximizing** selection.

Power statements for argmax-$\hat p$ selection fail for non-monotone certificates such as EB: the selected system need not maximize the bound. This is one motivation for §C. The Chernoff-kl certificate (Theorem 1) has width $\approx\sqrt{2\bar p(1-\bar p)c}$, which does not adapt to $\rho$. It is therefore rate-suboptimal by the factor $(1-\rho)^{-1/2}$, while (A.1) attains the rate of Theorem A.3.

### A.2 Lower bounds

**Construction (environment level).** Fix $p\in(0,1)$ and $\rho\in(0,1)$ with $a=\sqrt{\rho p(1-p)}<\min(p,1-p)$, an integer $m\ge1$, $K=2^k$ candidates, and $\varepsilon\in(0,a]$. Let $\eta=\varepsilon/(2a)\le\frac12$.

- Each (environment $j$, candidate $c$) pair receives an independent *type* $\theta_{jc}\in\{-,+\}$. Given the type, candidate $c$'s $m$ outcomes in environment $j$ are i.i.d. $\mathrm{Bern}(p\mp a)$, independent across candidates.
- Under $P_0$, $\Pr(\theta_{jc}=+)=\frac12$ for all $c$. Under $P_\ell$, the same holds except that $\Pr(\theta_{j\ell}=+)=\frac12+\eta$.
- Under $P_0$, every candidate has $\mu_{\rm env}=p$, $\sigma^2=p(1-p)$, $\tau^2=a^2$, intra-environment correlation exactly $\rho$, and $D_{\rm eff}=1+(m-1)\rho$.
- Under $P_\ell$, candidate $\ell$ has $\mu_{\rm env}=p+2\eta a=p+\varepsilon$.

**Theorem A.2 (environment-level minimax lower bound).** Every certifier $(\hat\jmath,L)$ that is $\delta$-valid for $\mu_{\rm env}$ at $P_0$ satisfies
$$\frac1K\sum_{\ell}\Pr_{P_\ell}(L>p)\ \le\ \delta+\frac12\sqrt{\frac{(1+\chi_1^2)^n-1}{K}},\qquad \chi_1^2\ \le\ \frac{\varepsilon^2}{\sigma^2}\min\Big\{\frac1\rho,\ c_p\,m\Big\}\ \le\ C_p\frac{m\varepsilon^2}{\sigma^2D_{\rm eff}},$$
with $c_{1/2}=1$, $C_{1/2}=2$, and $c_p=2$, $C_p=3$ for general $p$. Consequently, average power $\ge1-\beta>\delta$ requires
$$\varepsilon^2\ \ge\ \frac{\sigma^2D_{\rm eff}}{C_pN}\ln\!\big(1+4\cdot2^k(1-\beta-\delta)^2\big)\ \ge\ \frac{\sigma^2D_{\rm eff}\,\big(k\ln2+2\ln(2(1-\beta-\delta))\big)}{C_p\,N},\tag{A.5}$$
whenever the right-hand side does not exceed $a^2$ (the range of the construction).

*Proof.* As in Theorem 5, $\Pr_{P_0}(L>p)\le\delta$ and $\bar P(L>p)\le P_0(L>p)+\frac12\sqrt{\chi^2(\bar P\|P_0)}$.

*Tensorization.* The likelihood ratio $dP_\ell/dP_0$ depends only on candidate $\ell$'s data. These data are i.i.d. across environments, with per-environment law $Q_1=(\frac12-\eta)A+(\frac12+\eta)B$ under $P_\ell$ and $Q_0=\frac12(A+B)$ under $P_0$, where $A=\mathrm{Bin}(m,p-a)$ and $B=\mathrm{Bin}(m,p+a)$; the success count is sufficient. For $\ell\ne\ell'$ the ratios involve disjoint independent coordinates, each of mean one. Hence $\chi^2(\bar P\|P_0)=((1+\chi_1^2)^n-1)/K$ with $\chi_1^2=\chi^2(Q_1\|Q_0)$.

*Bounding $\chi_1^2$.* Since $Q_1-Q_0=\eta(B-A)$,
$$\chi_1^2=\eta^2\!\int\!\frac{(B-A)^2}{(A+B)/2}=2\eta^2\Delta(A,B),\qquad \Delta(A,B)=\int\frac{(B-A)^2}{A+B}.$$
Two bounds on $\Delta$:

- (i) $(B-A)^2\le(A+B)^2$ gives $\Delta\le2$, so $\chi_1^2\le4\eta^2=\varepsilon^2/a^2=\varepsilon^2/(\rho\sigma^2)$.
- (ii) $(B-A)^2=(\sqrt A-\sqrt B)^2(\sqrt A+\sqrt B)^2\le2(A+B)(\sqrt A-\sqrt B)^2$ gives $\Delta\le2\int(\sqrt A-\sqrt B)^2=4(1-\mathrm{BC}(A,B))$. The Bhattacharyya coefficient tensorizes: $\mathrm{BC}(A,B)=\beta_1^m$, with $\beta_1=\sqrt{p^2-a^2}+\sqrt{(1-p)^2-a^2}$.
  - *General $p$:* $\sqrt{p^2-a^2}\ge p-a^2/p$ (square both sides; valid because $a\le p$), and likewise for $1-p$. So $\beta_1\ge1-a^2/(p(1-p))=1-\rho$, and by Bernoulli's inequality $1-\beta_1^m\le m(1-\beta_1)\le m\rho$. Therefore $\chi_1^2\le8\eta^2m\rho=2m\varepsilon^2/\sigma^2$.
  - *$p=\frac12$:* $\beta_1=\sqrt{1-4a^2}=\sqrt{1-\rho}$ exactly. For $m\ge2$, $1-(1-\rho)^{m/2}\le m\rho/2$, so $\chi_1^2\le m\varepsilon^2/\sigma^2$. For $m=1$ the data are a single $\mathrm{Bern}(p)$ versus $\mathrm{Bern}(p+\varepsilon)$ outcome, and $\chi_1^2=\varepsilon^2/\sigma^2$ exactly.

*Constant.* With $D_{\rm eff}=1+(m-1)\rho\le1+m\rho$,
$$\min\{\tfrac1\rho,c_pm\}\frac{D_{\rm eff}}{m}\le\min\{\tfrac1{m\rho},c_p\}(1+m\rho)\le1+c_p.$$
This holds by cases: if $m\rho\le1/c_p$ the bound is $c_p(1+m\rho)\le c_p+1$; otherwise it is $(1+m\rho)/(m\rho)<1+c_p$. Hence $C_p=1+c_p$.

*Rearrangement.* Use $(1+x)^n\le e^{nx}$, rearrange, and apply $\ln(1+y)\ge\ln y$. $\square$

*Numerical check.* Over $p\in\{0.5,0.3,0.1\}$, 11 values of $m\in[1,1000]$, 7 values of $\rho\in[0.01,0.95]$ and $\varepsilon/a\in\{0.05,0.5,1\}$:
- the intermediate bound $\varepsilon^2\sigma^{-2}\min\{1/\rho,c_pm\}$ was never violated;
- the exact $\chi_1^2$ (from `chi2_cluster_mixture`) never exceeded $1.17\,m\varepsilon^2/(\sigma^2D_{\rm eff})$ at $p=\frac12$, or $1.34\,m\varepsilon^2/(\sigma^2D_{\rm eff})$ otherwise.

The proven constants 2 and 3 are therefore conservative by less than a factor of about 2.3.

**Theorem A.3 (task-level lower bound with design effect $1-\rho$).** Condition on environments with types $p_j\in\{p-a,p+a\}$, *shared by all candidates*.
- Under $P_0^E$, candidate outcomes in environment $j$ are i.i.d. $\mathrm{Bern}(p_j)$, independent across candidates.
- Under $P_\ell^E$, candidate $\ell$ has $\mathrm{Bern}(p_j+\varepsilon)$.

Every certifier that is $\delta$-valid for $\mu_{\rm task}$ conditionally on environments at $P_0^E$ satisfies
$$\frac1K\sum_\ell\Pr_{P^E_\ell}(L>\bar p_E)\le\delta+\frac12\sqrt{\frac{\prod_j\big(1+\frac{\varepsilon^2}{p_j(1-p_j)}\big)^m-1}{K}},$$
where $\bar p_E=\frac1n\sum_jp_j$ is every candidate's $\mu_{\rm task}$ under $P_0^E$. At $p=\frac12$, $p_j(1-p_j)=\frac14-a^2=\sigma^2(1-\rho)=\sigma_w^2$ for every $j$, so average power $1-\beta$ requires
$$\varepsilon^2\ \ge\ \sigma_w^2\Big[\big(1+4\cdot2^k(1-\beta-\delta)^2\big)^{1/N}-1\Big]\ \ge\ \frac{\sigma^2(1-\rho)\,(k\ln2+2\ln(2(1-\beta-\delta)))}{N}.$$

*Proof.* This is Theorem 5 conditionally on the environments, with per-task $\chi^2$ equal to $\varepsilon^2/(p_j(1-p_j))$, which is multiplicative over the $N$ independent tasks. $\square$

### A.3 Rates and the tasks-versus-environments question

**Corollary A.4 (two-level rates).** Fix $\delta,\beta$ and let $b=k$ bits (uniform prior over $2^k$ candidates).

(i) *Task level.* The certifiable gain is $\Theta\big(\sqrt{\sigma^2(1-\rho)\,b/N}\big)$ in the regime $b\lesssim N$. The leading-order upper and lower constants are $\sqrt{2\ln 2}$ (A.4) and $\sqrt{\ln2}$ (A.3), a ratio of $\sqrt2$ as $k\to\infty$.

(ii) *Environment level, variance term.* For every certifier, the certifiable gain is at least $\sqrt{\sigma^2D_{\rm eff}\,k\ln2/(C_pN)}\,(1-o(1))$. The EB certificate with bound-maximizing selection achieves $\sqrt{2\sigma^2D_{\rm eff}k\ln2/N}\,(1+o(1))+O(k/n)$. The ratio of the leading constants is $\sqrt{2C_p}$, which equals 2 at $p=\frac12$.

(iii) *Environment level, additive term.* Call a certificate *Occam-type, $D$-measurable* if it is a union of per-hypothesis tests at level $\delta\pi(h)$, each a function of the cluster-level differences only. For such certificates, power $>0$ at the alternative in which every environment has deterministic gain $\varepsilon$ requires $\varepsilon\ge2^{(b+\log_2(1/\delta))/n}-1\ge(b\ln2+\ln(1/\delta))/n$ (Theorem B.1(iii)). The EB term $7L/(3(n-1))$ matches this up to the constant $7/3$. **[FLAG 2: for general (non-$D$-measurable, non-Occam) certifiers, an $\Omega(b/n)$ additive lower bound is not proved here.]**

(iv) *Allocation.* The squared variance term is
$$\frac{\sigma^2D_{\rm eff}}{N}=\sigma^2\Big(\frac{\rho}{n}+\frac{1-\rho}{nm}\Big).$$
At fixed $n$, raising $m$ removes at most the $(1-\rho)/(nm)$ part:
- the floor $\sigma^2\rho/n$, and the entire additive $b/n$ term, respond only to $n$;
- with $m\ge(1-\rho)/\rho$, the variance term is within a factor 2 of its $m\to\infty$ floor;
- with per-environment cost $c_E$ and per-task cost $c_T$, minimizing the variance term at fixed budget gives $m^*=\sqrt{(c_E/c_T)(1-\rho)/\rho}$ (Cochran's classical cluster-sampling allocation); the $b/n$ term pushes the optimum further toward environments.

For $\mu_{\rm task}$, only $N$ and $\sigma^2(1-\rho)$ matter.

*Proof.* (i)–(iii) combine Theorems A.1–A.3 and B.1. In (ii), $(A.5)$ uses $\ln(1+4\cdot2^k(1-\beta-\delta)^2)=k\ln2+O(1)$. (iv) is algebra on (A.0). $\square$

**Empirical anchor (SWE-bench Verified, $n=12$, $N=500$).** We used `swebench_icc.py` on 170 submissions with pooled success in $(0.02,0.98)$, with a one-way ANOVA ICC estimator for unequal sizes.
- The median $\hat\rho$ is 0.036 (IQR 0.025–0.052).
- The variance of the unweighted environment mean, relative to i.i.d. sampling, is $D_{\rm eff,env}=8.09$ (median; IQR 7.71–8.65). Most of this inflation is due to the very unequal repository sizes, not to $\rho$.
- The task-level factor is $1-\hat\rho\approx0.964$.

So on SWE-bench the task-level gain from conditioning on repositories is negligible: about 2% in width. The environment-level variance term behaves like $\approx500/8.1\approx62$ effective tasks, and the additive term like $n=12$.

**Simulation checks** (`simA1_coverage.py`, `simA2_lowerbound.py`; $\delta=0.05$).
- *Coverage.* 45 settings ($\rho\in\{0,0.05,0.1,0.2,0.4\}$, $n\in\{12,50,200\}$, $m\in\{4,16,64\}$), $K=64$ candidates, $b=6$, bound-maximizing selection, 1000 replications each.
  - Minimum coverage: Theorem 1 (task kl) 0.994; Theorem A.1(a) 0.999; env-kl 1.000; env-EB 1.000.
  - The naive ($b=0$) certificate covered as little as 0.614.
  - The task-level certificate read as a bound on $\mu_{\rm env}$ covered as little as 0.13, and degraded monotonically with $D_{\rm eff}$ (Fig. A(c)).
  - Width ratio of (A.1) to Theorem 1: 0.87–1.48. Theorem A.1(a) is narrower only for $\rho\ge0.2$ with $N\ge3200$, because of the variance-estimation overhead and the split of $\delta$. Recommendation: report the minimum of the two certificates at $\delta/2$ each, which costs 1 bit.
- *Tightness.* Needles with $k=6$, $n\in\{400,2000\}$, $\rho\in\{0.15,0.4\}$, $m\in\{1,\dots,64\}$; 800 replications ($n=400$) or 266 ($n=2000$) per point.
  - The 50%-power gain of the Neyman–Pearson test (an upper bound on every certifier's average power) is 1.47–1.61 times the exact-$\chi^2$ lower bound across all 28 settings. The lower bound therefore has the right shape in $(m,\rho,n)$.
  - The EB certificate is within a factor 1.47–2.15 of the NP optimum at $n=2000$, and 1.84–2.78 at $n=400$. It improves with $m$ and saturates at the $\rho/n$ floor: at $n=2000$, $\rho=0.15$, it falls from 0.053 ($m=1$) to 0.027 ($m=64$).
  - The kl environment certificate does not improve with $m$ (0.042 throughout), so it falls behind NP by up to a factor of 3.24 (Fig. A(a,b)).

---

## §B Sharpness of the repository-level limit

Setting of Proposition 1: two systems $A,B$; $D_j=Z_j(A)-Z_j(B)\in[-1,1]$ i.i.d. across environments under Model C; $\Delta_{\rm env}=\mathbb ED$; level $\alpha=\delta2^{-b}$.

**Theorem B.1 (exact repository-level budget).**

(i) *Validity.* For any $\alpha\in(0,1)$, the **product certificate**
$$L_\otimes(D)=\Big(\alpha\prod_{j=1}^n(1+D_j)\Big)^{1/n}-1$$
satisfies $\Pr(L_\otimes>\Delta_{\rm env})\le\alpha$ for every instance of Model C. The test $T_\otimes=\mathbb 1\{\prod_j(1+D_j)\ge1/\alpha\}$ satisfies $\Pr(T_\otimes=1)\le\alpha$ whenever $\Delta_{\rm env}\le0$. Both are coordinatewise nondecreasing in $D$, hence top-monotone.

(ii) *Achievability.* $T_\otimes$ certifies $\Delta_{\rm env}>0$ if and only if
$$b\ \le\ \sum_{j=1}^n\log_2(1+D_j)-\log_2(1/\delta).$$
At the top observation $D=\mathbf1$ this reads $b\le n-\log_2(1/\delta)$: **Proposition 1's limit is attained with equality.** At constant gain $D_j\equiv\varepsilon$ it reads $b\le n\log_2(1+\varepsilon)-\log_2(1/\delta)$.

(iii) *Converse (no monotonicity needed).* Let $T$ be any test, possibly randomized, that depends on the data only through $(D_1,\dots,D_n)$ and is valid at level $\alpha$ for $H_0:\Delta_{\rm env}\le0$ over Model C. If $\Pr_U(T(\varepsilon\mathbf 1,U)=1)=\gamma$ for some $\varepsilon\in(0,1]$, then $\alpha\ge\gamma(1+\varepsilon)^{-n}$. The same holds for tests that use the full observation, provided they certify at the observation $o_\varepsilon$ in which every task has $Y(A)=\varepsilon$ and $Y(B)=0$. If $T$ is deterministic, coordinatewise nondecreasing and certifies at some $d$, then $\alpha\ge(1+\max_jd_j)^{-n}$.

(iv) *Exactness at constant gains.* Among deterministic $D$-measurable certificates, the largest bit budget at which a constant per-environment gain $\varepsilon$ can be certified is exactly
$$b^*(\varepsilon)=n\log_2(1+\varepsilon)-\log_2(1/\delta),$$
attained by $T_\otimes$. At $\varepsilon=1$ this recovers $n-\log_2(1/\delta)$ ($7.68$ bits at $n=12$, $36.68$ at $n=41$). In particular, Proposition 1's conclusion holds for **every** $D$-measurable certificate that certifies at the top observation, not only top-monotone ones.

*Proof.* (i) Let $\Delta=\Delta_{\rm env}$. If $\Delta=-1$ then $D\equiv-1$ a.s., so $L_\otimes=-1$ and the claim is trivial. Otherwise $M=\prod_j(1+D_j)/(1+\Delta)$ is a product of independent nonnegative factors of mean one, so $\mathbb EM=1$. Also $L_\otimes>\Delta\iff\alpha^{1/n}(\prod(1+D_j))^{1/n}>1+\Delta\iff M>1/\alpha$. Markov's inequality gives $\Pr(M>1/\alpha)\le\alpha$. For the test, under $\Delta\le0$, $\mathbb E\prod(1+D_j)=(1+\Delta)^n\le1$, and Markov gives $\Pr(\prod(1+D_j)\ge1/\alpha)\le\alpha$. Monotonicity holds because each factor $1+D_j\ge0$ is nondecreasing.

(ii) Take $\log_2$ of $\prod(1+D_j)\ge2^b/\delta$.

(iii) Use two environment types. Type $+$ (probability $1/(1+\varepsilon)$): every task has deterministic scores $Y(A)=\varepsilon$, $Y(B)=0$. Type $-$: $Y(A)=0$, $Y(B)=1$. Cluster sizes are drawn independently of type. Then $D_j\in\{\varepsilon,-1\}$, and
$$\Delta_{\rm env}=\frac{\varepsilon}{1+\varepsilon}-\frac{\varepsilon}{1+\varepsilon}=0,$$
so $H_0$ holds. The event "all $n$ environments are of type $+$" has probability $(1+\varepsilon)^{-n}$; on it, $D=\varepsilon\mathbf1$ and the observation is $o_\varepsilon$. Since $U$ is independent of the data, $\alpha\ge\Pr(T=1)\ge\gamma(1+\varepsilon)^{-n}$. For the monotone statement, $d\le(\max_jd_j)\mathbf1$, so $T$ also certifies at $(\max_j d_j)\mathbf1$; apply the first part with $\varepsilon=\max_jd_j$.

(iv) Combine (ii) at $D\equiv\varepsilon$ with (iii) at $\gamma=1$ and $\alpha=\delta2^{-b}$. $\square$

**Corollary B.2 ("all gains positive" is not enough; the sign test answers a different question).**

(a) For every $b\ge0$ and $n$, there are data sets in which all $n$ per-repository gains are positive but no $D$-measurable valid certificate certifies $\Delta_{\rm env}>0$. By (iii), certifying at $\varepsilon\mathbf1$ needs $b\le n\log_2(1+\varepsilon)-\log_2(1/\delta)$, which is negative once $\varepsilon<2^{\log_2(1/\delta)/n}-1$: below 0.284 at $n=12$ and 0.076 at $n=41$, even at $b=0$. The premise of the original target (B), "certify whenever all per-environment gains are positive", is therefore false for $\Delta_{\rm env}$.

(b) The exact sign test of $H_0:\theta_{\rm env}=\Pr(D>0)\le\frac12$ certifies $\theta_{\rm env}>\frac12$ whenever all $n$ differences are positive and $b\le n-\log_2(1/\delta)$, whatever their magnitude. This is because $\Pr_{H_0}(\text{all positive})\le2^{-n}$. However, $\theta_{\rm env}>\frac12$ does not imply $\Delta_{\rm env}>0$. In the instance of (iii), $\theta_{\rm env}=1/(1+\varepsilon)>\frac12$ while $\Delta_{\rm env}=0$, and all 12 gains are positive with probability 0.319 ($\varepsilon=0.1$) or 0.788 ($\varepsilon=0.02$). So the threshold $n-\log_2(1/\delta)$ is tight in two senses: magnitude-free for the *majority-of-repositories* estimand $\theta_{\rm env}$, and at maximal gains for the *mean* estimand $\Delta_{\rm env}$. Here $\theta_{\rm env}$ refers to the $m$-task cluster difference, so it is design-dependent.

**Remark B.3 (practice; open gap).**
- $T_\otimes$ is the Kelly bet at the boundary ($\lambda=1$). It is maximally aggressive: one repository with $D_j=-1$ makes it vacuous. For reporting, hedge it with the kl or betting certificate at $\delta/2$ each, which costs 1 bit.
- *Frontier* (Fig. B; `simB_frontier.csv`). At $n=41$ and $\varepsilon=0.5$, the product certificate tolerates 19.66 bits against 3.42 for Chernoff-kl, while PAC-Bayes-kl and EB fail even at $b=0$. At $n=12$ and $\varepsilon=0.5$: 2.70 bits against none.
- *Gap.* For non-constant $d$, the converse uses $\max_jd_j$ and the achievability uses $\sum_j\log_2(1+d_j)$. Whether $\prod_j(1+d_j)$ is the exact limit for permutation-invariant monotone certificates is **open [FLAG 3]**. For non-permutation-invariant tests it is not: for $d=(1,0,\dots,0)$, the converse instance argument gives only a constant bound on $\alpha$.
- *Score model.* Part (iii) uses deterministic fractional scores, which Model C allows: $[0,1]$ scores, e.g. the mean of $R$ runs. For single-run binary outcomes, the converse holds at $\varepsilon\in\{1/m,\dots,1\}$ only up to the probability of the exact pattern **[FLAG 4]**.

*Monte Carlo checks* (`simB_sharpness.py`).
- *Extremal instance.* 2,000,000 replications per row. The false-certification rate of $T_\otimes$ just inside the threshold ($b=b^*-10^{-6}$) was 0.01583 (SE 0.00009) against $\alpha=0.015625$ at $(n,\varepsilon)=(6,1)$, and 0.03889 against 0.03902 at $(8,0.5)$. At $b=b^*+0.25$ it was 0 in both cases. The bound is tight as stated.
- *Random instances.* Over 24 Beta-distributed instances ($n\in\{12,41\}$, $b\in\{0,4,8\}$), miscoverage of $L_\otimes$ never exceeded $\alpha$; the maximum was 0.0096 at $\alpha=0.05$.

---

## §C Certification-aware search

### C.1 Bound-maximizing selection

*Setting.*
- $\mathcal H$ is countable and the prior $\pi$ satisfies A1.
- $\{L_h\}$ is a family of data-dependent lower bounds with $\Pr(\mu(h)<L_h)\le\delta\pi(h)$ for every $h$. Examples are Theorems 1, 2 and A.1, at sample size $N$ (task level, conditionally on environments) or $n$ (environment level). Below, "$N$" stands for whichever applies.
- The search visits a set $\mathcal V\subseteq\mathcal H$, which may depend arbitrarily on the data (A3).
- **Bound-maximizing selection** is $\hat h_{\rm BM}\in\arg\max_{h\in\mathcal V}L_h$.
- For the kl certificate $L_h=\underline{\rm kl}^{-1}(\hat p(h),c_h)$ with $c_h=(b(h)\ln2+\ln(1/\delta))/N$, define
$$\mathrm{Pen}_N(\mu,b;\delta,\delta')=\sqrt{\frac{2\mu}{N}}\Big(\sqrt{b\ln2+\ln\tfrac1\delta}+\sqrt{\ln\tfrac1{\delta'}}\Big).$$

**Theorem C.1 (validity and oracle inequalities).**

(a) $\Pr\big(\mu(\hat h_{\rm BM})<L_{\hat h_{\rm BM}}\big)\le\delta$.

(b) *Fixed comparator.* Let $h^\star$ be data-independent with $\Pr(h^\star\in\mathcal V)=1$, for example any element of a pre-registered knob grid that is always evaluated. With probability $\ge1-\delta-\delta'$,
$$\mu(\hat h_{\rm BM})\ \ge\ L_{\hat h_{\rm BM}}\ \ge\ \mu(h^\star)-\mathrm{Pen}_N\big(\mu(h^\star),b(h^\star);\delta,\delta'\big).$$
Hence $\mu(\hat h_{\rm BM})\ge\max_{h\in\mathcal H_0}[\mu(h)-\mathrm{Pen}_N(\mu(h),b(h);\delta,\delta')]$ for any data-independent, always-visited set $\mathcal H_0$, because the maximizing comparator is itself data-independent.

(c) *Uniform over the visited set.* With probability $\ge1-\delta-\delta'$,
$$\mu(\hat h_{\rm BM})\ \ge\ \sup_{h\in\mathcal V}\Big[\mu(h)-\sqrt{\frac{2\mu(h)}{N}}\Big(\sqrt{b(h)\ln2+\ln\tfrac1\delta}+\sqrt{b(h)\ln2+\ln\tfrac1{\delta'}}\Big)\Big].$$

(d) *Select-then-certify has no oracle guarantee.* Take $\mathcal H=\{h_1,h_2\}$ with $\pi(h_1)=\frac12$, $\pi(h_2)=2^{-B}$ and $\mu(h_1)=\mu(h_2)=\mu$, with exchangeable outcomes. Argmax-$\hat p$ selection picks $h_2$ with probability $\ge\frac12(1-\Pr(\hat p_1=\hat p_2))$. Its certificate is then $\le\hat p(h_2)-\sqrt{(B\ln2+\ln(1/\delta))/(2N)}\cdot$(a factor bounded away from 0 for $\mu\in(0,1)$), whereas bound-maximization loses only $O(\sqrt{\mu\ln(2/\delta)/N})$. Thus $\mathbb E[L_{\rm EMP}]\le\mathbb E[L_{\rm BM}]-\Omega(\sqrt{B/N})$ as $B$ grows.

*Proof.*
- (a) The event $\{\forall h:\mu(h)\ge L_h\}$ has probability $\ge1-\delta$ by a union bound, and $\hat h_{\rm BM}\in\mathcal H$.
- (b) $L_{\hat h_{\rm BM}}\ge L_{h^\star}$ because $h^\star\in\mathcal V$. Let $x=\hat p(h^\star)$ and $c=c_{h^\star}$.
  - By the lower Chernoff tail (Lemma 1 applied to $1-X$) and $\mathrm{kl}(\mu-t\|\mu)\ge t^2/(2\mu)$ (fact (ii) in the proof of Prop. 2), $x\ge x_0:=\mu-t$ with $t=\sqrt{2\mu\ln(1/\delta')/N}$, with probability $\ge1-\delta'$.
  - $x\mapsto\underline{\rm kl}^{-1}(x,c)$ is nondecreasing, and $\underline{\rm kl}^{-1}(x_0,c)\ge\max\{0,x_0-\sqrt{2x_0c}\}\ge\mu-t-\sqrt{2\mu c}$ (fact (i), $x_0\le\mu$). If $x_0<0$, the right-hand side is negative and the bound is trivial.
  - Substitute $c$. The first inequality is (a).
- (c) Apply the lower tail for every $h$ at level $\delta'\pi(h)$ and take a union bound. On the joint event, $L_{\hat h}\ge L_h\ge\mu(h)-\ldots$ for every $h\in\mathcal V$ simultaneously, so data-dependent $\mathcal V$ is allowed.
- (d) By exchangeability, $\Pr(\hat p_2>\hat p_1)=\Pr(\hat p_1>\hat p_2)$. On $\{\hat p_2>\hat p_1\}$, the selected certificate is $\underline{\rm kl}^{-1}(\hat p_2,c_2)$ with $c_2\ge B\ln2/N$, and Pinsker's inequality in reverse, $\mathrm{kl}(x\|q)\le(x-q)^2/(q(1-q))$, gives $x-\underline{\rm kl}^{-1}(x,c)\ge\sqrt{c\,q(1-q)}$. $\square$

*Remark.* (a) is standard. The content is (b)–(c): the certified value of bound-maximization is within the best $b(h)$-dependent penalty of the best hypothesis, with the penalty evaluated at that hypothesis's own description length and variance proxy. Part (c) allows the visited set to be generated adaptively by an LLM proposer that sees all scores.

### C.2 The hierarchical prior

**Corollary C.2 (hierarchical prior; Ladder and token-budget bounds as special cases).** Let $\pi=\sum_{i}\lambda_i\pi_i$ with $\sum_i\lambda_i\le1$ and $\lambda_i>0$. The components are:
- $\pi_1$: uniform over a pre-registered structured knob grid $\mathcal S$, $|\mathcal S|=K$;
- $\pi_2(h)=P_M(s(\mathrm{diff}(h,h_0))\mid c_0)$: the LM likelihood of the diff from a pre-registered default scaffold $h_0$ (Definition 5 of `theory.md`);
- $\pi_3$, a **transcript code**: fix before data a proposer map $\Phi$ from (query index $t$, decision transcript prefix, independent randomness $\xi$) to systems. Put mass $w(t,j)=1/(T_{\max}(K_{\max}+1)\binom{t-1}{j})$ on each prefix of length $t-1$ containing $j\le K_{\max}$ improvements, and let $\pi_3(h)$ be the total mass of prefixes mapped to $h$.

Then $\pi$ is a valid prior (A1, conditionally on $\xi$), and
$$b(h)\ \le\ \min_i\big[b_i(h)+\log_2(1/\lambda_i)\big].$$
Theorem C.1 holds with this $b$.

Concretely:
- (1) A knob setting costs $\le\log_2K+\log_2(1/\lambda_1)$.
- (2) A free-text edit costs $\le-\log_2P_M(\mathrm{diff})+\log_2(1/\lambda_2)$.
- (3) Every system queried by a ladder-type protocol, in which the proposer sees only past accept/reject decisions, costs
$$b\le\log_2T_{\max}+\log_2(K_{\max}+1)+\log_2\binom{t-1}{j_t}+\log_2(1/\lambda_3),$$
*whatever its LM description length*. Examples: 16.2 bits for $(T_{\max},K_{\max})=(20,3)$ and 29.1 bits for $(50,5)$, both before the $\log_2(1/\lambda_3)$ term, against 95–406 LM bits in the ALFWorld case study.

Recovering Bertran, Roth & Wu (arXiv:2606.11045):
- Their Corollary 2 is the case $\pi=$ uniform over $V^{\le B}$, giving $b=(B+1)\log_2|V|$.
- Their Corollaries 3–4 (Ladder) are the case $\lambda_3=1$ restricted to checkpoint models, with a code of mass $1/(K_{\max}N_j)$, $N_j=\binom{T_{\max}-1}{j-1}$, giving $b=\log_2(K_{\max}N_j)$. This matches their $\ln(2N_j/\delta_j)$ with $\delta_j=\delta/K_{\max}$, up to their two-sided factor 2.

*Proof.*
- $\sum_h\pi(h)=\sum_i\lambda_i\sum_h\pi_i(h)\le\sum_i\lambda_i\le1$. For $\pi_3$, $\sum_t\sum_{j\le K_{\max}}\binom{t-1}{j}w(t,j)\le1$.
- $\pi_3$ is fixed given $\xi$, which is independent of the evaluation data. A1 therefore holds conditionally on $\xi$, and Theorem 1 holds conditionally, hence unconditionally.
- $\pi(h)\ge\lambda_i\pi_i(h)$ for each $i$ gives the bound on $b(h)$.
- Under decision-only feedback, the system queried at $t$ equals $\Phi(t,\text{prefix},\xi)$ for the realized prefix, which has $\pi_3$-mass $\ge w(t,j_t)$.
- The special cases follow by substitution. $\square$

*Remark (what the mixture buys).* With $\lambda_i=\frac13$, the certificate is never more than $\log_23=1.58$ bits worse than the best single code, *for every $h$ simultaneously*. Combined with Theorem C.1(c), bound-maximization automatically chooses among a cheap knob setting, a cheap free-text edit, and a ladder-certified checkpoint.

**Simulation** (`simC_search.py`; Model T; $K=64$ knobs with LM cost $U(20,40)$ bits; 200 free-text candidates with LM cost $U(95,406)$ bits, matching the ALFWorld range; $\lambda=\frac12$; 2000 replications).
- *Typical landscape.*
  - At $N=324$: bound-maximization under the hierarchical prior certifies 0.302 on average, against 0.307 (knob prior only), 0.243 (LM prior only) and 0.121 (argmax-$\hat p$ then certify).
  - At $N=3000$ the hierarchical prior switches to free-text candidates in 98% of runs: 0.377, against 0.354 (knob only) and 0.377 (LM only).
  - At $N=10^4$: 0.428 against 0.413 for argmax-then-certify.
- *Strong free-text edit* (+0.25 at 95 bits). The hierarchical prior picks it from $N=1000$: 0.367 against 0.335 (knob only).
- Coverage was $\ge0.996$ for every rule. The fixed-comparator and uniform oracle inequalities held in 100% of replications.

### C.3 Search split versus certification split

**Theorem C.3 (certification with a search-dependent prior).** Let $S_1,S_2$ be independent samples (a task split under Model T or conditionally on environments, or an environment split for $\mu_{\rm env}$). Let $\pi_1$ be any sub-probability on $\mathcal H$ measurable with respect to $(S_1,U)$. Then the Occam certificate on $S_2$ at levels $\delta\pi_1(h)$ is valid simultaneously for all $h$, and hence for any selection depending on $(S_1,S_2)$. With $\pi_1=\nu\,\mathrm{Unif}(\mathcal T_r(S_1))+(1-\nu)\pi$, where $\mathcal T_r$ is any top-$r$ list computed from $S_1$:
- $b_1(h)\le\log_2(r/\nu)$ on the list;
- $b_1(h)\le b(h)+\log_2(1/(1-\nu))$ everywhere.

Holdout is the case $r=1$, $\nu=1$.
*Proof.* Conditionally on $(S_1,U)$, $\pi_1$ is a fixed prior and $S_2$ has its unconditional law. Apply Theorem 1 conditionally and integrate. $\square$

**Proposition C.4 (guarantee dominance and the guarantee-optimal split).** Use the Pinsker/Hoeffding scale: $\underline{\rm kl}^{-1}(x,c)\ge x-\sqrt{c/2}$, and $\hat p\ge\mu-\sqrt{\ln(1/\delta')/(2N)}$ with probability $\ge1-\delta'$. Write $\ell=\ln\frac1\delta$, $\ell'=\ln\frac1{\delta'}$, and $\ell_s,\ell_s'$ for the analogous levels used to analyze selection on $S_1$.

- *Full-sample* bound-maximization under $\pi$ has guarantee $\mu(h^\star)-G_F(b^\star)$, with $G_F(b)=(\sqrt{b\ln2+\ell}+\sqrt{\ell'})/\sqrt{2N}$.
- *Split:* bound-maximization on $S_1$ ($N_1=(1-\rho)N$) under $\pi$, then certify $\hat h_1$ on $S_2$ ($N_2=\rho N$) at 0 bits. The guarantee is $\mu(h^\star)-G_S(b^\star,\rho)$, with
$$G_S(b,\rho)=\frac{A_1}{\sqrt{2(1-\rho)N}}+\frac{A_2}{\sqrt{2\rho N}},\qquad A_1=\sqrt{b\ln2+\ell_s}+\sqrt{\ell_s'},\quad A_2=\sqrt\ell+\sqrt{\ell'}.$$

Then:

(i) $G_F(b)\le G_S(b,\rho)$ for all $b\ge0$ and $\rho\in(0,1)$. If $\delta_s'\le\frac12$, then also $G_F(b+1)\le G_S(b,\rho)$. Hence full-sample bound-maximization under the mixture $\frac12\pi+\frac12\pi_{\rm sel}$ dominates every split in guarantee, where $\pi_{\rm sel}$ is any data-independent code that the split's selection analysis would use.

(ii) $\min_\rho G_S(b,\rho)=(A_1^{2/3}+A_2^{2/3})^{3/2}/\sqrt{2N}$, attained at
$$\rho^*=\frac{A_2^{2/3}}{A_1^{2/3}+A_2^{2/3}}.$$
Since $G_F\le(A_1+A_2)/\sqrt{2N}$ by (i), $\min_\rho G_S/G_F\ge(A_1^{2/3}+A_2^{2/3})^{3/2}/(A_1+A_2)\ge1$; the last ratio equals $\sqrt2$ when $A_1=A_2$.

(iii) A split can therefore beat full-sample certification only in *expected* certified value, and only when the prior does not encode the selection (Approximation 1 of `theory.md`). The remedy is to add the selection code to the prior, not to split.

*Proof.*
- (i) $\sqrt{b\ln2+\ell}+\sqrt{\ell'}\le\sqrt{b\ln2}+\sqrt\ell+\sqrt{\ell'}\le A_1+A_2\le A_1/\sqrt{1-\rho}+A_2/\sqrt\rho$. With the extra bit, $\sqrt{(b+1)\ln2+\ell}\le\sqrt{b\ln2}+\sqrt{\ln2}+\sqrt\ell$, and $\sqrt{\ln 2}\le\sqrt{\ell_s'}$.
- (ii) Minimize $a(1-\rho)^{-1/2}+c\rho^{-1/2}$ by setting the derivative to zero: $(\rho/(1-\rho))^{3/2}=c/a$. The value is $(a^{2/3}+c^{2/3})^{3/2}$, with $a=A_1$ and $c=A_2$.
- The two guarantees follow from Theorem C.1(b) in Pinsker form, applied to the full sample, or to $S_1$ followed by a fixed-hypothesis bound on $S_2$ given $S_1$. $\square$

**Simulation** (`simC_split.csv`; 256 independent candidates; $N=1000$; 3000 replications; "dense" landscape).
- With a matched 8-bit prior, full-sample bound-maximization certifies 0.530, against at most 0.516 for holdout (at $\rho=0.60$).
- With a 48-bit prior that does not encode the search (prior mismatch), full-sample drops to 0.461 and holdout wins (0.515 at $\rho=0.65$). Full-sample with the mixture prior that adds the 8-bit search code recovers 0.527.
- The guarantee-optimal fraction $\rho^*$ (formula: 0.451 at 8 bits, 0.369 at 48 bits) matched the grid minimizer of $G_S$ (0.45, 0.35). The expectation-optimal holdout fraction was larger (0.60–0.65), as expected from the optimism bias.
- Minimum coverage over all rules was 0.988; the Monte Carlo SE is about 0.002.

---

## §D Novelty (summary; details in `novelty_v2.md`)

- **A.** All three closest papers assume i.i.d. evaluation items: Bertran et al. Thm 1 and Cor 2–4; REUSE Assumption 1, Prop. 1 and Lemmas A1–A3; Allouah & Duchi Defs 2.2–2.3 and Thms 3.4, 3.6, 3.8, 3.9. None has a two-level estimand, a design effect or a cluster-level lower bound.
- **B.** No counterpart in any of the three.
- **C.** Bertran et al.'s Cor. 2–4 become special cases of a mixture prior, which also realizes their open LM-likelihood prior. The oracle inequality for bound-maximization, and the guarantee dominance of full-sample certification over splitting, have no analogue in REUSE (Thm 1 gives validity and a cumulative certificate; Prop. 1 gives detection thresholds) or in Allouah & Duchi (Thms 3.8–3.9 give estimation accuracy of best-so-far values).

## §E Flags (steps not fully verified)

1. **[FLAG 1]** Theorem A.1(c) uses the *upper* deviation of the sample standard deviation from Maurer & Pontil (2009, Thm 10). I recall that theorem as two-sided, $|\sqrt{V_n}-\sigma|\le\sqrt{2\ln(1/\delta)/(n-1)}$ with each side at level $\delta$, but did not re-derive it here. If only the lower side holds, replace it with the self-bounding variance bound of Maurer (2006), which changes only constants in the third term of (A.3).
2. **[FLAG 2]** The additive $\Omega(b/n)$ term of Corollary A.4(iii) is proved only for Occam-type, $D$-measurable certifiers. For arbitrary certifiers the lower bound is the variance term of Theorem A.2 plus Theorem 6 at $\rho=1$.
3. **[FLAG 3]** Theorem B.1 is exact at constant gains. For heterogeneous gains, the gap between $\sum_j\log_2(1+d_j)$ and $n\log_2(1+\max_jd_j)$ is open.
4. **[FLAG 4]** The converse B.1(iii) uses fractional deterministic scores, which Model C allows. For single-run binary outcomes it needs $\varepsilon m\in\mathbb N$ and holds up to the probability of the realized task pattern.
5. Theorem A.2 requires $\varepsilon\le a=\sigma\sqrt\rho$. When $\rho$ is tiny, the bound is informative only for $k\lesssim C_p\,n\rho m/D_{\rm eff}$. Outside this range use Theorem 5 with $N$, which is weaker, or Theorem 6 at $\rho=1$.
6. Theorem A.1(a) is valid but in practice narrower than Theorem 1 only for $\rho\gtrsim0.2$ with $N$ in the thousands. On SWE-bench ($\hat\rho\approx0.036$) it gives no practical gain. Its role is to show that the minimax task-level rate carries the factor $1-\rho$.
7. Theorem C.1(d) is stated with an $\Omega(\cdot)$; the constant depends on $\mu$ and was not optimized.
8. Proposition C.4 compares *guarantees* (upper bounds on worst-case shortfall), not expected certificates. It does not contradict the expected-value break-even of Proposition 3 and Approximation 1 of `theory.md`.
