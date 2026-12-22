# Validity of the exact paired bounds when tasks are not identically distributed (Model C)

Working notes for the appendix. Everything below marked **Proved** has a complete proof in this file (and in `hetero_validity.tex`). Everything marked **Conjecture** or **Numerical** is not proved; the evidence and the scripts that produce it are listed.

## 0. Setting, notation, summary

There are $N$ independent tasks. Task $i$ has outcome $X_i\in\{+1,0,-1\}$ with $P(X_i=+1)=p_i$, $P(X_i=-1)=q_i$, $p_i+q_i\le 1$. Let $n_+=\#\{i:X_i=+1\}$, $n_-=\#\{i:X_i=-1\}$, $D=n_++n_-$, $\bar p=N^{-1}\sum_i p_i$, $\bar q=N^{-1}\sum_i q_i$, $\Delta=\bar p-\bar q$. The null is $H_0:\Delta\le 0$. No assumption is made that the $(p_i,q_i)$ are equal. Model C (tasks i.i.d. within an environment, environments different) is the special case in which the vector $(p_i,q_i)_i$ takes one value per environment, so every result below covers it.

$\mathrm{Bin}(k,\theta)$ denotes a binomial variable, $\mathrm{PB}(\theta_1,\dots,\theta_n)$ a Poisson-binomial variable (a sum of independent Bernoulli($\theta_i$)).

**Clopper–Pearson (CP) bounds at level $a$.** $\mathrm{LCB}_a(x)=0$ if $x=0$, otherwise the unique $\theta$ with $P(\mathrm{Bin}(N,\theta)\ge x)=a$. $\mathrm{UCB}_a(x)=1$ if $x=N$, otherwise the unique $\theta$ with $P(\mathrm{Bin}(N,\theta)\le x)=a$. Note $\mathrm{UCB}_a(x)=1-\mathrm{LCB}_a(N-x)$. Put
$$\ell_1:=\mathrm{LCB}_a(1)=1-(1-a)^{1/N}.$$

**Tests.**
* (T1) exact one-sided sign test: reject iff $P(\mathrm{Bin}(D,1/2)\ge n_+)\le\alpha$. Write $c_k=\min\{x\in\{0,\dots,k+1\}: P(\mathrm{Bin}(k,1/2)\ge x)\le\alpha\}$, $\beta_k=P(\mathrm{Bin}(k,1/2)\ge c_k)\le\alpha$ (the attained conditional level when $D=k$), and
$$\alpha^*_N:=\max_{1\le k\le N}\beta_k\ \le\ \alpha .$$
* (T2) McNemar size bound (construction in Section 4).
* (T3) CP discordant-pair bound $L=\mathrm{LCB}_{\alpha/2}(n_+)-\mathrm{UCB}_{\alpha/2}(n_-)$ (both with $N$ trials). "Valid" means $P(L>\Delta)\le\alpha$ for every parameter.

**Summary of status.**

| Claim | Status |
|---|---|
| T3 valid under arbitrary heterogeneity, every $N$, every $\alpha\le 1/2$ (Theorem 2) | **Proved**. Uses Hoeffding's one-sided tail inequality (proved here, Lemma B) and Doerr's (2018) bound $P(\mathrm{Bin}(n,m/n)>m)\ge 1/4$ (cited, and checked numerically for $n\le 3000$) |
| Each one-sided CP piece of T3 on its own is **not** valid at its nominal level $\alpha/2$ under heterogeneity. Its exact worst case is $N(1-(1-\alpha/2)^{1/N})>\alpha/2$ (Proposition 1) | **Proved** (sharp). The union over the two pieces still holds |
| T1: the worst case over $H_0$ is attained in an explicit finite-dimensional family $\mathcal F_N$ (Proposition 3) | **Proved** |
| T1 valid when every task satisfies $p_i\le q_i$; when there are no ties ($p_i+q_i=1$); when $p_i/(p_i+q_i)$ is common to all tasks; and when $(N+1)2^{-N}>\alpha$ (Proposition 4) | **Proved** |
| T1 has size $\le (N+1)\alpha$ in general, and a modified sign test using a point probability is exactly valid (Proposition 5) | **Proved** (weak fallback) |
| T1: $\sup_{H_0}P(\text{reject})=\alpha^*_N\le\alpha$ for all $N,\alpha$ (Conjecture 6) | **Open.** No counterexample found. Exhaustive search over $\mathcal F_N$ for all $N\le18$ (8 values of $\alpha$ from $0.25$ to $0.05/256$), $N=20$ (7 values), and selected $\alpha$ for $N=22,24,28,32,40$ ($N=40$ fully enumerated at $\alpha=0.05\cdot2^{-16}$). Random-sample search over $\mathcal F_{60}$. Searches of the full model with strata, $N=30$–$60$ |
| T2 as a test of $\Delta\le 0$ is T1 at level $\alpha/2$; as a confidence bound at $\Delta\ne0$ it is not settled | Remarks only |
| b-bit union over a countable class carries over | **Proved** for T3. For T1 it holds as soon as T1 is valid, so it rests on Conjecture 6 (or on the special cases of Proposition 4) |

---

## 1. Two facts about Poisson-binomial tails

**Lemma A (extremal structure; cf. Hoeffding 1956).** Let $g:\{0,\dots,n\}\to\mathbb R$, $\mu\in[0,n]$, $\mathcal P_\mu=\{\theta\in[0,1]^n:\sum_i\theta_i=\mu\}$, $S_\theta\sim\mathrm{PB}(\theta)$. The maximum of $E g(S_\theta)$ over $\mathcal P_\mu$ is attained. Every maximiser $\theta^*$ that minimises $\sum_i\theta_i^2$ among all maximisers has all its coordinates lying in $(0,1)$ equal to one another. Equivalently, its coordinates take at most the three values $0,t,1$.

*Proof.* $E g(S_\theta)$ is a polynomial in $\theta$ and $\mathcal P_\mu$ is compact. So the set $\mathcal M$ of maximisers is non-empty and compact, and $\sum\theta_i^2$ attains its minimum on $\mathcal M$ at some $\theta^*$. Fix $i\ne j$, put $\sigma=\theta_i+\theta_j$, $\pi=\theta_i\theta_j$, $S'=S-\xi_i-\xi_j$, $G_r=E g(S'+r)$. Since $P(\xi_i+\xi_j=2)=\pi$, $P(\xi_i+\xi_j=1)=\sigma-2\pi$ and $P(\xi_i+\xi_j=0)=1-\sigma+\pi$,
$$E g(S)=(1-\sigma)G_0+\sigma G_1+\pi\,\Gamma_{ij},\qquad \Gamma_{ij}=G_2-2G_1+G_0. \tag{1.1}$$
Moving $(\theta_i,\theta_j)$ along $\theta_i+\theta_j=\sigma$ changes neither $S'$ nor $\sigma$, so it changes only $\pi$. Suppose $\theta^*_i\ne\theta^*_j$ are both in $(0,1)$. Small moves in either direction stay feasible, and they increase or decrease $\pi$ strictly. Maximality therefore forces $\Gamma_{ij}=0$. Then replacing both coordinates by $\sigma/2$ keeps the value, so the new point is in $\mathcal M$. It lowers $\sum\theta^2$ by $(\theta_i-\theta_j)^2/2>0$, a contradiction. $\square$

**Lemma B (one-sided tail domination; Hoeffding 1956).** Let $S\sim\mathrm{PB}(\theta_1,\dots,\theta_n)$ with $\sum\theta_i=\mu$. If $c$ is an integer with $c\ge\mu+1$, then $P(S\ge c)\le P(\mathrm{Bin}(n,\mu/n)\ge c)$. Symmetrically, if $c\le\mu-1$, then $P(S\le c)\le P(\mathrm{Bin}(n,\mu/n)\le c)$.

*Proof.* Take $g=\mathbf 1\{\cdot\ge c\}$ and let $\theta^*$ be as in Lemma A. It has $s$ ones, $r$ zeros and $m$ coordinates equal to some $t\in(0,1)$, with $\mu=s+mt$. If $r=s=0$, then $\theta^*=(\mu/n)\mathbf 1$ and the claim holds because $\theta^*$ is a maximiser. Suppose $r+s\ge1$. If $m=0$ and $r=0$, then $\mu=n<c$ and both sides are $0$. If $m=0$ and $s=0$, then $\mu=0$ and both sides are $0$. Otherwise choose a pair $(i,j)$ as follows: (i) $\theta_i=0,\theta_j=t$; (ii) $\theta_i=1,\theta_j=t$ (one of these exists when $m\ge1$); (iii) $\theta_i=0,\theta_j=1$ (when $m=0$, $r,s\ge1$). For this $g$, $g(x+2)-2g(x+1)+g(x)=\mathbf 1\{x=c-2\}-\mathbf 1\{x=c-1\}$, so $\Gamma_{ij}=P(S'=c-2)-P(S'=c-1)$. We claim $\Gamma_{ij}\ge0$. Granting the claim, replacing $(\theta_i,\theta_j)$ by $(\sigma/2,\sigma/2)$ raises $\pi$, so by (1.1) the value does not decrease. The new point is therefore a maximiser with strictly smaller $\sum\theta^2$ (it drops by $(\theta_i-\theta_j)^2/2$), which contradicts the choice of $\theta^*$. Hence $r=s=0$.

*Proof of the claim.* $S'=s'+\mathrm{Bin}(m',t)$ with $(s',m')=(s,m-1)$, $(s-1,m-1)$, $(s-1,m)$ in cases (i), (ii), (iii).
* In case (iii) with $m=0$, $S'=s-1$ is constant and $c\ge\mu+1=s+1$, so $P(S'=c-1)=0$.
* Otherwise, if $c-1>s'+m'$ then $P(S'=c-1)=0$.
* Also $c-1\le s'$ is impossible: $c-1\ge\mu\ge s\ge s'$ would force $s'=s=\mu$ and $mt=0$, which none of the cases allows.
* So $s'\le c-2<s'+m'$, and with $j=c-2-s'$,
$$\frac{P(S'=c-1)}{P(S'=c-2)}=\frac{(m'-j)\,t}{(j+1)(1-t)}\le1\iff (m'+1)t\le c-1-s'.$$
In case (i) this reads $\mu\le c-1$; in case (ii) $\mu\le c$; in case (iii) $\mu+t\le c$. All three hold because $c\ge\mu+1$ and $t<1$.

The lower-tail statement follows by applying the upper-tail one to $n-S\sim\mathrm{PB}(1-\theta_i)$. $\square$

*Remark.* Lemma A is the structural part of Hoeffding's (1956) Theorem 3, and Lemma B is the one-sided form of his Theorem 4 (the form given in the hint). **Flag:** I could not open the original paper in this session, so the theorem *numbers* should be checked against it before citing. The proofs above are self-contained, so only the attribution depends on that check. Lemma B was also checked numerically: `t3_onesided.py`, part (a), covers every $\{0,t,1\}$ configuration with $n\le60$ on a $t$-grid of 201 points and every $c\ge\mu+1$. The largest value of PB tail minus binomial tail was $2\times10^{-15}$, i.e. rounding.

**Lemma C (Doerr 2018).** For integers $1\le m\le n-1$, $P(\mathrm{Bin}(n,m/n)>m)\ge 1/4$.

Cited from B. Doerr, *Statist. Probab. Lett.* 139 (2018) 67–74. As I recall it, the abstract states the result for $0.29/n\le p<1$, which contains $p=m/n$ with $1\le m\le n-1$. **Flag:** I did not re-check the statement in the paper. Numerically, the minimum over $2\le n\le 3000$ is exactly $1/4$, attained at $n=2,m=1$ (`t3_onesided.py`, part (b)). In the applications below only the much weaker bound $P(\mathrm{Bin}(n,m/n)>m)\ge\alpha/2$ is needed.

---

## 2. T3 (CP discordant-pair bound)

**Proposition 1 (one-sided CP bound for a Poisson-binomial mean; sharp).** Let $a\in(0,1/4]$ and $S\sim\mathrm{PB}(\theta_1,\dots,\theta_N)$ with mean $\bar p=N^{-1}\sum\theta_i$.
1. If $\bar p\ge\ell_1$, then $P(\mathrm{LCB}_a(S)>\bar p)<a$.
2. If $\bar p<\ell_1$, then $\{\mathrm{LCB}_a(S)>\bar p\}=\{S\ge1\}$ and $P(\mathrm{LCB}_a(S)>\bar p)\le N\bar p<N\ell_1$.
3. Consequently $\sup_{\theta\in[0,1]^N}P(\mathrm{LCB}_a(S)>\bar p)=N\ell_1=N\bigl(1-(1-a)^{1/N}\bigr)$. For $N\ge2$ this lies strictly between $a$ and $-\ln(1-a)$. The supremum is not attained but is approached by $\theta=(N\bar p,0,\dots,0)$ as $\bar p\uparrow\ell_1$.

The mirror statement holds for $\mathrm{UCB}_a$: $P(\mathrm{UCB}_a(S)<\bar p)<a$ if $1-\bar p\ge\ell_1$, and $\le N(1-\bar p)$ otherwise.

*Proof.* For $1\le x\le N$, $\theta\mapsto P(\mathrm{Bin}(N,\theta)\ge x)$ is continuous and strictly increasing, so $\mathrm{LCB}_a(x)>\bar p\iff P(\mathrm{Bin}(N,\bar p)\ge x)<a$, and $\mathrm{LCB}_a(0)=0\le\bar p$. Let $c=\min\{x\in\{1,\dots,N\}:P(\mathrm{Bin}(N,\bar p)\ge x)<a\}$, with $c=N+1$ if there is no such $x$. The tail decreases in $x$, so $\{\mathrm{LCB}_a(S)>\bar p\}=\{S\ge c\}$.

(1) $\bar p\ge\ell_1$ means $P(\mathrm{Bin}(N,\bar p)\ge1)\ge a$, so $c\ge2$. If $c=N+1$ the event is empty. Otherwise suppose $c<N\bar p+1$. Then $(c-1)/N<\bar p$ and $1\le c-1\le N-1$. By monotonicity in the success probability and Lemma C,
$$P(\mathrm{Bin}(N,\bar p)\ge c)\ge P(\mathrm{Bin}(N,\tfrac{c-1}N)>c-1)\ge\tfrac14\ge a,$$
which contradicts the definition of $c$. So $c\ge N\bar p+1$, and Lemma B gives $P(S\ge c)\le P(\mathrm{Bin}(N,\bar p)\ge c)<a$.

(2) $\bar p<\ell_1\iff P(\mathrm{Bin}(N,\bar p)\ge1)<a\iff c=1$. Then $P(S\ge1)=1-\prod(1-\theta_i)\le\sum\theta_i=N\bar p$.

(3) Bernoulli's inequality gives $(1-a)^{1/N}\le1-a/N$, so $N\ell_1\ge a$, strictly for $N\ge2$. Hence (1)–(2) give $\sup\le N\ell_1$. The configuration $\theta=(N\bar p,0,\dots,0)$ is admissible because $N\bar p<N\ell_1\le-\ln(1-a)<1$, and it has $P(S\ge1)=N\bar p\to N\ell_1$. Finally $1-e^{-y}\le y$ with $y=-\ln(1-a)/N$ gives $N\ell_1\le-\ln(1-a)$. The mirror statement follows from $\mathrm{UCB}_a(x)=1-\mathrm{LCB}_a(N-x)$ applied to $N-S\sim\mathrm{PB}(1-\theta_i)$. $\square$

So a single CP bound on the mean of non-identical Bernoullis is anti-conservative by a factor of at most $-\ln(1-a)/a\le 1+\frac{a}{2(1-a)}$. Examples: 1.0125 at $a=0.025$, $N=60$; $1+4.8\times10^{-5}$ at $a=0.025/256$; $1+1.9\times10^{-7}$ at $a=0.025/65536$ (`t3_onesided.out`). The failure happens only when $N\bar p<-\ln(1-a)$, i.e. when the expected number of successes is below about $a$. The exact supremum, computed independently through Lemma A over all $\{0,t,1\}$ configurations, matches $N\ell_1$ to 9–10 digits for $N\in\{1,2,5,10,20,40,60\}$ and $a\in\{0.25,0.025,0.025/256,0.025/65536\}$. At $a=0.025/65536$ the last digits are limited by float64 cancellation in $1-(1-a)^{1/N}$.

**Theorem 2 (T3 is valid under arbitrary heterogeneity).** Let $\alpha\in(0,1/2]$ and $a=\alpha/2$. For every $N$ and every independent tasks with arbitrary $(p_i,q_i)$,
$$P\bigl(\mathrm{LCB}_a(n_+)-\mathrm{UCB}_a(n_-)>\bar p-\bar q\bigr)\le\alpha .$$

*Proof.* $n_+\sim\mathrm{PB}(p_i)$ with mean $\bar p$, and $N-n_-\sim\mathrm{PB}(1-q_i)$ with mean $1-\bar q$. Let $E$ be the event in the display, $A=\{\mathrm{LCB}_a(n_+)>\bar p\}$ and $B=\{\mathrm{UCB}_a(n_-)<\bar q\}$. Then $E\subseteq A\cup B$. By the proof of Proposition 1 (applied directly, and in mirror form), $A=\{n_+\ge c\}$ and $B=\{n_-\le d-1\}$ for some integers $c\ge1$ and $0\le d\le N$. Note $-\ln(1-a)\le 2a$ for $a\le1/4$.

*Case (i): $1-\bar q<\ell_1$.* Then $B=\{n_-\le N-1\}$. Since $A\subseteq\{n_+\ge1\}\subseteq\{n_-\le N-1\}$, we get $P(E)\le P(B)=1-\prod q_i\le N(1-\bar q)<N\ell_1\le-\ln(1-a)\le 2a$.

*Case (ii): $1-\bar q\ge\ell_1$ and $\bar p<\ell_1$.* By Proposition 1(1), mirror form, $P(B)<a$. By Proposition 1(2), $A=\{n_+\ge1\}$. Then
$$P(A\cap B^c)\le\sum_i P(X_i=+1,\ n_-\ge d)=\sum_i p_i\,P(n_-^{(i)}\ge d)\le N\bar p\,(1-P(B)).$$
Here $n_-^{(i)}=\sum_{j\ne i}\mathbf 1\{X_j=-1\}$. The equality holds because $n_-=n_-^{(i)}$ on $\{X_i=+1\}$ and $n_-^{(i)}$ is independent of $X_i$. The last step uses $n_-^{(i)}\le n_-$. Hence, since $0\le N\bar p<1$,
$$P(E)\le P(B)+N\bar p(1-P(B))=N\bar p+P(B)(1-N\bar p)\le a+N\bar p(1-a)<a+(1-a)N\ell_1\le a+a.$$
The last step uses $N\ell_1\le-\ln(1-a)$ and $-(1-a)\ln(1-a)\le a$ (the function $a+(1-a)\ln(1-a)$ vanishes at $0$ and has derivative $-\ln(1-a)\ge0$).

*Case (iii): $1-\bar q\ge\ell_1$ and $\bar p\ge\ell_1$.* By Proposition 1(1) and its mirror, $P(E)\le P(A)+P(B)<2a$. $\square$

**Remarks on T3.**
* Theorem 2 needs $\alpha\le1/2$, through $a\le1/4$ in Lemma C. Lemma A and Lemma B need nothing.
* The union bound is genuinely needed in the form above. Each piece can exceed $\alpha/2$ (Proposition 1), and in Case (ii) the naive sum $P(A)+P(B)$ can exceed $\alpha$ by up to about $\alpha^2/8$. The argument recovers that slack from the fact that a task cannot be $+1$ and $-1$ at once.
* The worst case of T3 is at least $N\ell_1>\alpha/2$. Take task 1 with $(p_1,1-p_1)$, $p_1\uparrow N\ell_1$, and $q_i=1$ for $i\ge2$. Then $P(L>\Delta)=p_1$ exactly (`t3_corner.py`; for $N\ge40$ at $\alpha=0.05\cdot2^{-16}$ the script prints 0 because float64 cannot resolve $L-\Delta\approx10^{-17}$, but the identity is exact). Adversarial Nelder–Mead searches with 1–5 strata and $N\in\{5,10,20,40,60\}$, $\alpha\in\{0.05,0.05/256,0.05/65536\}$ (`t3_joint.py`, output `t3_joint.out`) never found more than $0.5000\,\alpha$. So the true worst case appears to be about $\alpha/2$, and T3 is conservative by roughly a factor of 2 in level. Theorem 2 only claims $\le\alpha$.

---

## 3. T1 (exact sign test / conditional McNemar)

Let $\phi(u,v)=\mathbf 1\{P(\mathrm{Bin}(u+v,1/2)\ge u)\le\alpha\}$ and $s(\mathbf p,\mathbf q)=E\,\phi(n_+,n_-)$. Throughout, $\alpha<1/2$.

### 3.1 Reduction to a finite-dimensional family (proved)

**Lemma 3.1 (monotonicity).** $\phi(u+1,v)\ge\phi(u,v)$ and $\phi(u,v)\ge\phi(u,v+1)$.

*Proof.* Let $k=u+v$ and $\xi\sim$Bernoulli(1/2) independent. Then $P(\mathrm{Bin}(k+1,\tfrac12)\ge u+1)=P(\mathrm{Bin}(k)+\xi\ge u+1)\le P(\mathrm{Bin}(k)\ge u)$, and $P(\mathrm{Bin}(k+1)\ge u)\ge P(\mathrm{Bin}(k)\ge u)$. $\square$

So changing any task outcome from $-1$ to $0$, or from $0$ to $+1$, can only turn acceptance into rejection.

**Lemma 3.2 (boundary).** $\sup_{H_0}s=\sup_{H_0^=}s$, where $H_0^==\{\sum p_i=\sum q_i\}$.

*Proof.* If $\sum p_i<\sum q_i$, put $\lambda=\sum p_i/\sum q_i\in[0,1)$. Couple $X_i'$ with $X_i$ by turning each $-1$ into $0$ independently with probability $1-\lambda$. Then $X'$ has parameters $(p_i,\lambda q_i)\in H_0^=$, with $n_+'=n_+$ and $n_-'\le n_-$. By Lemma 3.1, $\phi(n_+',n_-')\ge\phi(n_+,n_-)$. $\square$

**Lemma 3.3 (each task has two-point support).** $s$ attains its maximum on $H_0^=$ at a point where every task is of one of three types:
* (A) $p_i+q_i=1$: never a tie, $+1$ with probability $\theta_i$;
* (B) $q_i=0$: $+1$ with probability $a_i$, else $0$;
* (C) $p_i=0$: $-1$ with probability $b_i$, else $0$.

*Proof.* $H_0^=$ is compact and $s$ is continuous, so a maximiser exists. Fix all tasks but $i$, and fix $d_i=p_i-q_i$. The feasible set for $(p_i,q_i)$ is the segment $\{p-q=d_i,\ p,q\ge0,\ p+q\le1\}$. It keeps $\sum(p-q)$ fixed, and $s$ is affine on it. Move $(p_i,q_i)$ to an endpoint without lowering $s$, and do this for each $i$ in turn. The endpoints are $(d_i,0)$ and $(\frac{1+d_i}2,\frac{1-d_i}2)$ if $d_i\ge0$, and $(0,-d_i)$ and $(\frac{1+d_i}2,\frac{1-d_i}2)$ if $d_i<0$. $\square$

**Lemma 3.4 (equal parameters within each type).** The maximum is attained at a point where, in addition, the parameters within each type take at most the values $\{0,t,1\}$ for a single $t$ per type.

*Proof.* Fix the B and C tasks. The A tasks enter only through $S_A=\sum_{i\in A}\xi_i$ with $\xi_i\sim$Bernoulli$(\theta_i)$: $s=E\,g(S_A)$ with $g(x)=E\,\phi(x+n_+^{\rm rest},|A|-x+n_-^{\rm rest})$. The constraint fixes $\sum_{A}\theta_i$. Apply Lemma A. Then do the same for the B tasks (through $\sum a_i$) and the C tasks (through $\sum b_i$). $\square$

**Lemma 3.5 (a deterministic win–loss pair can be removed).** Replacing a task that is surely $+1$ and a task that is surely $-1$ by two sure ties keeps $H_0^=$ and does not lower $s$. In fact $\phi(u+1,v+1)\le\phi(u,v)$ for all $u,v$.

*Proof.* Let $k=u+v$ and $Y\sim\mathrm{Bin}(2,1/2)$ independent. Then
$$P(\mathrm{Bin}(k+2)\ge u+1)=P(\mathrm{Bin}(k)+Y\ge u+1)=P(\mathrm{Bin}(k)\ge u)+\tfrac14\bigl[P(\mathrm{Bin}(k)=u-1)-P(\mathrm{Bin}(k)=u)\bigr].$$
If $\phi(u+1,v+1)=1$, the left side is $\le\alpha<1/2$, which forces $u+1>(k+2)/2$, i.e. $u\ge(k+1)/2$. Then the pmf ratio $P(\mathrm{Bin}(k)=u)/P(\mathrm{Bin}(k)=u-1)=(k-u+1)/u\le1$, so $P(\mathrm{Bin}(k)\ge u)\le\alpha$ and $\phi(u,v)=1$. $\square$

**Proposition 3 (reduction).** For $\alpha<1/2$,
$$\sup_{H_0}P(\text{T1 rejects})=\max_{\mathcal F_N}s .$$
Here $\mathcal F_N$ is the set of configurations with $n_A$ type-A tasks at a common $\theta$, $n_B$ type-B tasks at a common $a$, $n_C$ type-C tasks at a common $b$, $d_+$ sure wins, $d_-$ sure losses, and the remaining tasks sure ties. The constraints are $n_A+n_B+n_C+d_++d_-\le N$, $\min(d_+,d_-)=0$, $\theta,a,b\in[0,1]$, and
$$n_A(2\theta-1)+n_Ba+d_+=n_Cb+d_- .$$
Explicitly $n_+=\mathrm{Bin}(n_A,\theta)+\mathrm{Bin}(n_B,a)+d_+$ and $n_-=n_A-\mathrm{Bin}(n_A,\theta)+\mathrm{Bin}(n_C,b)+d_-$, with the three binomials independent.

*Proof.* Combine Lemmas 3.2–3.5. Values $0$ and $1$ of the type parameters are sure ties or sure wins/losses. $\square$

Conjecture 6 below is equivalent to: on $\mathcal F_N$ the maximum is attained with $a,b\in\{0,1\}$ (no "random" ties). In that case $D$ is constant, and Proposition 4(b) finishes the argument.

### 3.2 Special cases that are fully proved

**Proposition 4.** Let $\alpha<1/2$.
* (a) *Per-task null.* If $p_i\le q_i$ for every $i$, then $P(\text{reject})\le\alpha^*_N$.
* (b) *No ties.* If $p_i+q_i=1$ for every $i$ and $\sum p_i\le N/2$, then $P(\text{reject})\le\beta_N\le\alpha$.
* (c) *Common conditional win rate.* If $p_i=\theta(p_i+q_i)$ for every $i$ with a common $\theta$ (tie rates arbitrary), and $H_0$ holds, then $P(\text{reject})\le\alpha^*_N$.
* (d) *Small $N$ or tiny $\alpha$.* If $(N+1)2^{-N}>\alpha$, then T1 rejects iff $n_-=0$ and $n_+\ge m:=\lceil\log_2(1/\alpha)\rceil$, and $P(\text{reject})\le2^{-m}=\alpha^*_N$ under $H_0$ (for $m\le N$; otherwise T1 never rejects).

*Proof.* (a), (c): Condition on the discordant set $S=\{i:X_i\ne0\}$. Given $S$, the signs are independent with $P(+1)=\theta_i=p_i/(p_i+q_i)\le1/2$; in (c), $\theta_i=\theta\le1/2$ because $H_0$ says $\theta\sum(p_i+q_i)\le(1-\theta)\sum(p_i+q_i)$. Couple $\mathbf 1\{U_i\le\theta_i\}\le\mathbf 1\{U_i\le1/2\}$. Then $n_+\mid S$ is stochastically smaller than $\mathrm{Bin}(|S|,1/2)$, so $P(\text{reject}\mid S)\le\beta_{|S|}\le\alpha^*_N$.

(b): $D=N$ and $n_+\sim\mathrm{PB}(p_i)$ with mean $\mu\le N/2$. Because $\beta_N\le\alpha<1/2$, we have $c_N\ge N/2+1\ge\mu+1$: for even $N$, $P(\mathrm{Bin}\ge N/2)>1/2$; for odd $N$, $P(\mathrm{Bin}\ge(N+1)/2)=1/2$. Lemma B then gives $P(n_+\ge c_N)\le P(\mathrm{Bin}(N,\mu/N)\ge c_N)\le\beta_N$.

(d): If $v\ge1$, then $P(\mathrm{Bin}(k,\frac12)\ge k-v)\ge(k+1)2^{-k}\ge(N+1)2^{-N}>\alpha$, because $(k+1)2^{-k}$ is non-increasing. So rejection forces $v=0$ and $2^{-u}\le\alpha$. Then, by Markov's inequality,
$$P(n_-=0,n_+\ge m)\le2^{-m}E\bigl[2^{n_+}\mathbf 1\{n_-=0\}\bigr]=2^{-m}\prod_i(1+p_i-q_i)\le2^{-m}e^{\sum(p_i-q_i)}\le2^{-m}.\qquad\square$$

For $\alpha=0.05\cdot2^{-16}$ we get $m=21$, and (d) covers every $N\le25$.

**Proposition 5 (weak general bound; an exactly valid variant).** For every $N$ and $\alpha<1/2$, $\sup_{H_0}P(\text{T1 rejects})\le(N+1)\alpha$. Moreover, the test that rejects iff $n_+\ge(D+1)/2$ and $(D+1)\,P(\mathrm{Bin}(D,\frac12)=n_+)\le\alpha$ is valid at level $\alpha$ under arbitrary heterogeneity.

*Proof.* For $\lambda\in[0,1]$ and any $(\mathbf p,\mathbf q)\in H_0$,
$$E[(1+\lambda)^{n_+}(1-\lambda)^{n_-}]=\prod_i(1+\lambda(p_i-q_i))\le e^{\lambda\sum(p_i-q_i)}\le1 .$$
Average over $\lambda\sim U[0,1]$ and put $W(u,v)=\int_0^1(1+\lambda)^u(1-\lambda)^v\,d\lambda$, so that $E\,W(n_+,n_-)\le1$. With $\lambda=2t-1$, $k=u+v$, and the Beta–binomial identity,
$$W(u,v)=2^{k+1}\!\int_{1/2}^1t^u(1-t)^v\,dt=\frac{2\,P(\mathrm{Bin}(k+1,\tfrac12)\le u)}{(k+1)\,P(\mathrm{Bin}(k,\tfrac12)=u)}\ \ge\ \frac1{(k+1)P(\mathrm{Bin}(k,\frac12)=u)}\quad\text{if }u\ge\tfrac{k+1}2 .$$
The variant's rejection event lies in $\{W\ge1/\alpha\}$, which has probability $\le\alpha$ by Markov's inequality.

If T1 rejects, then $P(\mathrm{Bin}(k,\frac12)\ge u)\le\alpha<\frac12$. This forces $u>k/2$, i.e. $u\ge(k+1)/2$. Also $P(\mathrm{Bin}(k)=u)\le P(\mathrm{Bin}(k)\ge u)\le\alpha$, hence $W\ge1/((N+1)\alpha)$. Markov's inequality gives the bound $(N+1)\alpha$. Neither part needs Lemma 3.2. $\square$

The variant costs at most $\log_2(N+1)$ bits of the level budget compared with T1. It is a rigorous fallback if Conjecture 6 cannot be settled.

### 3.3 The conjecture and the numerical evidence

**Conjecture 6.** For all $N\ge1$ and $\alpha\in(0,1/2)$: $\sup_{H_0}P(\text{T1 rejects})=\alpha^*_N=\max_{k\le N}P(\mathrm{Bin}(k,\tfrac12)\ge c_k)$. The value is attained by $k^*$ tasks with $p=q=1/2$ and $N-k^*$ sure ties. In particular T1 is valid at level $\alpha$.

The lower bound $\ge\alpha^*_N$ is trivial (that configuration is in $H_0$). Heterogeneity does raise the size above every *homogeneous* null, as already seen in `sign_size.py`. The conjecture says it never raises it above $\alpha^*_N$.

**Exhaustive search over $\mathcal F_N$** (`t1_exhaustive.py`, output `t1_exhaustive.out`). This is exhaustive over the integer part of a family that, by Proposition 3, contains a worst case. It enumerates every tuple $(n_A,n_B,n_C,d_+,d_-)$, grids the two free continuous parameters on each tuple ($31\times31$ for $N\le20$; $21\times21$ for $N=22,24$; $15\times15$ for $N=28,32$; $13\times13$ for $N=40,60$), and refines with Nelder–Mead (3 starts) every tuple whose grid maximum is $\ge0.5\,\alpha^*_N$ ($N\le20$) or $\ge0.8\,\alpha^*_N$ ($N\ge22$). Here $0.05/256\approx1.953\times10^{-4}$ and $0.05\cdot2^{-16}\approx7.629\times10^{-7}$.

| $N$ | $\alpha$ | tuples searched | tuples refined | $\alpha^*_N$ ($k^*$) | max found | exceeds $\alpha^*_N$? |
|---|---|---|---|---|---|---|
| 6 | 0.0001953 | 336 | 0 | 0 (0) | 0 | no |
| 6 | 0.001 | 336 | 0 | 0 (0) | 0 | no |
| 6 | 0.005 | 336 | 0 | 0 (0) | 0 | no |
| 6 | 0.01 | 336 | 0 | 0 (0) | 0 | no |
| 6 | 0.02 | 336 | 3 | 0.015625 (6) | 0.015625 | no |
| 6 | 0.05 | 336 | 10 | 0.03125 (5) | 0.03125 | no |
| 6 | 0.1 | 336 | 19 | 0.0625 (4) | 0.0625 | no |
| 6 | 0.25 | 336 | 50 | 0.25 (2) | 0.25 | no |
| 8 | 0.0001953 | 825 | 0 | 0 (0) | 0 | no |
| 8 | 0.001 | 825 | 0 | 0 (0) | 0 | no |
| 8 | 0.005 | 825 | 3 | 0.00390625 (8) | 0.00390625 | no |
| 8 | 0.01 | 825 | 10 | 0.0078125 (7) | 0.0078125 | no |
| 8 | 0.02 | 825 | 20 | 0.015625 (6) | 0.015625 | no |
| 8 | 0.05 | 825 | 32 | 0.0351562 (8) | 0.0351562 | no |
| 8 | 0.1 | 825 | 69 | 0.0625 (4) | 0.0625 | no |
| 8 | 0.25 | 825 | 161 | 0.25 (2) | 0.25 | no |
| 10 | 0.0001953 | 1716 | 0 | 0 (0) | 0 | no |
| 10 | 0.001 | 1716 | 3 | 0.000976562 (10) | 0.000976562 | no |
| 10 | 0.005 | 1716 | 20 | 0.00390625 (8) | 0.00390625 | no |
| 10 | 0.01 | 1716 | 34 | 0.0078125 (7) | 0.0078125 | no |
| 10 | 0.02 | 1716 | 54 | 0.0195312 (9) | 0.0195312 | no |
| 10 | 0.05 | 1716 | 87 | 0.0351562 (8) | 0.0351562 | no |
| 10 | 0.1 | 1716 | 85 | 0.0898438 (9) | 0.0898438 | no |
| 10 | 0.25 | 1716 | 354 | 0.25 (2) | 0.25 | no |
| 12 | 0.0001953 | 3185 | 0 | 0 (0) | 0 | no |
| 12 | 0.001 | 3185 | 20 | 0.000976562 (10) | 0.000976562 | no |
| 12 | 0.005 | 3185 | 55 | 0.00390625 (8) | 0.00390625 | no |
| 12 | 0.01 | 3185 | 81 | 0.0078125 (7) | 0.0078125 | no |
| 12 | 0.02 | 3185 | 133 | 0.0195312 (9) | 0.0195312 | no |
| 12 | 0.05 | 3185 | 201 | 0.0351562 (8) | 0.0351562 | no |
| 12 | 0.1 | 3185 | 208 | 0.0898438 (9) | 0.0898438 | no |
| 12 | 0.25 | 3185 | 673 | 0.25 (2) | 0.25 | no |
| 14 | 0.0001953 | 5440 | 10 | 0.00012207 (13) | 0.00012207 | no |
| 14 | 0.001 | 5440 | 57 | 0.000976562 (10) | 0.000976562 | no |
| 14 | 0.005 | 5440 | 115 | 0.00390625 (8) | 0.00390625 | no |
| 14 | 0.01 | 5440 | 155 | 0.0078125 (7) | 0.0078125 | no |
| 14 | 0.02 | 5440 | 271 | 0.0195312 (9) | 0.0195312 | no |
| 14 | 0.05 | 5440 | 186 | 0.0461426 (13) | 0.0461426 | no |
| 14 | 0.1 | 5440 | 432 | 0.0898438 (9) | 0.0898438 | no |
| 14 | 0.25 | 5440 | 1191 | 0.25 (2) | 0.25 | no |
| 16 | 0.0001953 | 8721 | 34 | 0.00012207 (13) | 0.00012207 | no |
| 16 | 0.001 | 8721 | 125 | 0.000976562 (10) | 0.000976562 | no |
| 16 | 0.005 | 8721 | 215 | 0.00390625 (8) | 0.00390625 | no |
| 16 | 0.01 | 8721 | 264 | 0.0078125 (7) | 0.0078125 | no |
| 16 | 0.02 | 8721 | 495 | 0.0195312 (9) | 0.0195312 | no |
| 16 | 0.05 | 8721 | 371 | 0.0461426 (13) | 0.0461426 | no |
| 16 | 0.1 | 8721 | 800 | 0.0898438 (9) | 0.0898438 | no |
| 16 | 0.25 | 8721 | 2002 | 0.25 (2) | 0.25 | no |
| 18 | 0.0001953 | 13300 | 63 | 0.000137329 (17) | 0.000137329 | no |
| 18 | 0.001 | 13300 | 230 | 0.000976562 (10) | 0.000976562 | no |
| 18 | 0.005 | 13300 | 364 | 0.00390625 (8) | 0.00390625 | no |
| 18 | 0.01 | 13300 | 427 | 0.0078125 (7) | 0.0078125 | no |
| 18 | 0.02 | 13300 | 818 | 0.0195312 (9) | 0.0195312 | no |
| 18 | 0.05 | 13300 | 667 | 0.0481262 (18) | 0.0481262 | no |
| 18 | 0.1 | 13300 | 1374 | 0.0898438 (9) | 0.0898438 | no |
| 18 | 0.25 | 13300 | 3229 | 0.25 (2) | 0.25 | no |
| 20 | 0.0001953 | 19481 | 128 | 0.000137329 (17) | 0.000137329 | no |
| 20 | 0.001 | 19481 | 369 | 0.000976562 (10) | 0.000976562 | no |
| 20 | 0.01 | 19481 | 387 | 0.00960541 (19) | 0.00960541 | no |
| 20 | 0.02 | 19481 | 1250 | 0.0195312 (9) | 0.0195312 | no |
| 20 | 0.05 | 19481 | 1132 | 0.0481262 (18) | 0.0481262 | no |
| 20 | 0.1 | 19481 | 2253 | 0.0898438 (9) | 0.0898438 | no |
| 20 | 0.25 | 19481 | 4992 | 0.25 (2) | 0.25 | no |
| 22 | 0.0001953 | 27600 | 69 | 0.000137329 (17) | 0.000137329 | no |
| 22 | 0.05 | 27600 | 90 | 0.0481262 (18) | 0.0481262 | no |
| 24 | 0.0001953 | 38025 | 105 | 0.000138581 (24) | 0.000138581 | no |
| 24 | 0.01 | 38025 | 185 | 0.00960541 (19) | 0.00960541 | no |
| 28 | 7.629e-07 | 67425 | 33 | 4.76837e-07 (21) | 4.76837e-07 | no |
| 28 | 0.0001953 | 67425 | 81 | 0.000155374 (27) | 0.000155374 | no |
| 32 | 7.629e-07 | 111265 | 93 | 4.76837e-07 (21) | 4.76837e-07 | no |
| 40 | 7.629e-07 | 259161 | 31 | 7.00587e-07 (33) | 7.00587e-07 | no |
| 40 | 0.05 | 40000 (random sample) | 187 | 0.0494359 (37) | 0.0494359 | no |
| 60 | 7.629e-07 | 30000 (random sample of ~1.1M) | 20 | 7.00587e-07 (33) | 7.00587e-07 | no |
| 60 | 0.0001953 | 30000 (random sample of ~1.1M) | 51 | 0.000194065 (44) | 0.000194065 | no |
| 60 | 0.05 | 30000 (random sample of ~1.1M) | 157 | 0.0494359 (37) | 0.0494359 | no |

Rows marked "random sample" used a uniform random sample of the integer tuples (seed 0); every other row enumerates all tuples. For $N=40$, $\alpha=0.05\cdot2^{-16}$ the run is a full enumeration (259,161 tuples, $13\times13$ grid). An earlier grid-only pass (`t1_exhaustive_v1_gridonly.out`: $N\le24$, $\alpha\in\{0.25,\dots,0.001\}$, all tuples, no refinement except the top 40) agrees. In every row the maximiser found is a balanced configuration ($\theta=1/2$, $a=b=0$, with $n_A=k^*$), and no row exceeds $\alpha^*_N$.

*Caveats.* (i) The continuous parameters are gridded and then refined locally. A narrow peak of a tuple whose grid maximum is below $0.5\alpha^*_N$ ($N\le20$) or $0.8\alpha^*_N$ ($N\ge22$) would be missed. The size is a polynomial of degree $\le N$ in $(\theta,a)$, so this is unlikely but not excluded. (ii) The rows for $N=60$ (and $N=40$, $\alpha=0.05$) cover only part of the tuples.

**Searches of the full model, without using the reduction** (`t1_strata.py`, output `t1_strata.out`). The searches use Model C structure: 2–5 strata with random multiplicities summing to $N$ and 100 Nelder–Mead restarts. They also evaluate two structured families: F1 = $k$ fair tasks, $d$ sure wins and $N-k-d$ tasks losing with probability $d/(N-k-d)$ (the "rare losses balance sure wins" design); F2 = $k$ tasks with $p=q=r$, $n_B$ tasks winning with probability $a$, and the rest losing with probability $n_Ba/n_C$.

| $N$ | $\alpha$ | $\alpha^*_N$ ($k^*$) | strata search max / $\alpha^*_N$ | structured families max / $\alpha^*_N$ |
|---|---|---|---|---|
| 30 | 7.629e-07 | 4.76837e-07 (21) | 1.0000 | 1.0000 |
| 30 | 0.0001953 | 0.000162457 (30) | 1.0000 | 0.9564 |
| 30 | 0.05 | 0.0493686 (30) | 1.0000 | 0.9748 |
| 40 | 7.629e-07 | 7.00587e-07 (33) | 1.0000 | 1.0000 |
| 40 | 0.0001953 | 0.000162457 (30) | 1.0000 | 1.0000 |
| 40 | 0.05 | 0.0494359 (37) | 1.0000 | 1.0000 |
| 50 | 7.629e-07 | 7.00587e-07 (33) | 1.0000 | 1.0000 |
| 50 | 0.0001953 | 0.000194065 (44) | 1.0000 | 1.0000 |
| 50 | 0.05 | 0.0494359 (37) | 1.0000 | 1.0000 |
| 60 | 7.629e-07 | 7.00587e-07 (33) | 0.9868 | 1.0000 |
| 60 | 0.0001953 | 0.000194065 (44) | 1.0000 | 1.0000 |
| 60 | 0.05 | 0.0494359 (37) | 0.9949 | 1.0000 |


In every case the best value equals $\alpha^*_N$ to all printed digits, or falls slightly short where Nelder–Mead did not converge onto the balanced point. Nothing exceeded $\alpha^*_N$.

The earlier runs in `sign_size.py` (up to $N=20$) also never exceeded $\alpha^*_N$.

**What a proof would need.** Conditional on the discordant set $S$, $n_+\sim\mathrm{PB}(\theta_i:i\in S)$. Under $H_0^=$ only the *average* $E\sum_{i\in S}(\theta_i-\frac12)=0$ is controlled. Hoeffding's Lemma B controls the sets $S$ with $\sum_{S}\theta_i\le|S|/2$; the difficulty is the trade-off against the sets with a positive conditional excess. Two natural routes fail:
1. Product e-values (Proposition 5) cannot reach $\alpha^*_N$ in general. At $k^*$ the best tilt gives only the Chernoff bound, which is larger than $\beta_{k^*}$ by a factor of order $\sqrt{k^*}$.
2. Pairwise "equalization" of two tasks to their average law (which preserves $H_0^=$) is not always improving. The quadratic form $\frac14E[(L_i-L_j)^{*2}\phi]$ is indefinite, consistent with heterogeneous configurations beating homogeneous ones.

One structural fact that may help: conditional on $D=k$, $n_+$ is again Poisson-binomial with $k$ trials. Its probability generating function is the $t^k$ coefficient of the real-stable polynomial $\prod_i(1-\pi_i+t(q_i+p_is))$, which is real-rooted in $s$. This was not used in any proof above, and I have not checked it beyond this remark.

---

## 4. T2 (McNemar size bound)

The natural construction is as follows. Write $\Delta=\pi(2\theta-1)$ with $\pi=\bar p+\bar q$ and $\theta=\bar p/\pi$. Let $\theta_L=\mathrm{LCB}^{(D)}_{\alpha/2}(n_+)$ be the CP lower bound from $n_+\mid D\sim\mathrm{Bin}(D,\theta)$, and let $\pi_L,\pi_U$ be CP bounds for $\pi$ from $D\sim\mathrm{Bin}(N,\pi)$ at level $\alpha/2$, one-sided as needed. Set $\Delta_L=(2\theta_L-1)\pi_L$ if $\theta_L\ge1/2$ and $(2\theta_L-1)\pi_U$ otherwise. Under i.i.d. tasks this is valid by the union bound.

* *As a test of $H_0:\Delta\le0$:* $\Delta_L>0\iff\theta_L>1/2\iff P(\mathrm{Bin}(D,\frac12)\ge n_+)<\alpha/2$. This is T1 at level $\alpha/2$ (with strict inequality), so its status under heterogeneity is exactly that of Section 3.
* *As a confidence bound at $\Delta\ne0$:* two ingredients are needed under heterogeneity.
  1. The CP bound on $\pi$ from $D\sim\mathrm{PB}(p_i+q_i)$. By Proposition 1 it can exceed its level by a factor of up to $-\ln(1-a)/a$, but only when $N\pi<-\ln(1-a)$ or $N(1-\pi)<-\ln(1-a)$.
  2. Validity of the conditional binomial test of $\theta\le\theta_0$ for $\theta_0\ne1/2$ under heterogeneity. This is the analogue of Conjecture 6 with $1/2$ replaced by $\theta_0$; Proposition 3 extends verbatim, except Lemma 3.5. A small exhaustive search over the reduced family, on a coarse grid of 26 points per parameter with no refinement (`t2_theta0.py`, output `t2_theta0.out`; $N\in\{6,8,10\}$, $\theta_0\in\{0.2,0.35,0.65,0.8\}$, $\alpha\in\{0.05,0.01\}$) found no case above $\alpha^*_N(\theta_0)=\max_kP(\mathrm{Bin}(k,\theta_0)\ge c_k(\theta_0))$.

  I have not tried to prove T2 as a confidence bound.

---

## 5. b-bit union over a countable class

Let $\{h\}$ be countable, with prefix-free code lengths $b(h)$ fixed before seeing the data, so that $\sum_h2^{-b(h)}\le1$ (Kraft). Let $\alpha_h=\delta2^{-b(h)}$. If for each $h$ the event "the certificate for $h$ is wrong" has probability $\le\alpha_h$ under every parameter in $h$'s model, then $P(\exists h\text{ wrong})\le\sum_h\alpha_h\le\delta$. No independence between the $h$'s is needed. So:
* For T3 this is immediate from Theorem 2 (each $\alpha_h\le1/2$).
* For T1 it is immediate *once* T1 is valid at each $\alpha_h$. At present that rests on Conjecture 6, or on Proposition 4 when its hypotheses hold, e.g. (d) for $N\le25$ at $\alpha_h=0.05\cdot2^{-16}$. Proposition 5 gives a rigorous version with $\alpha_h$ replaced by $\alpha_h/(N+1)$, or with the variant test.
* The same union bound works with any mixture of certificates (e.g. T3 for some $h$ and the kl certificate for others).

---

## 6. Scripts (all in this folder; run with `../venv/bin/python`)

| Script | What it does | Output |
|---|---|---|
| `common.py` | rejection region, $c_k$, $\alpha^*_N$, exact joint law, CP bounds | – |
| `t3_onesided.py` | (a) numerical check of Lemma B; (b) Lemma C for $n\le3000$; (c) exact one-sided CP supremum vs $N\ell_1$ | `t3_onesided.out` |
| `t3_corner.py` | explicit configurations attaining $N\ell_1$ (one-sided CP, and T3) | `t3_corner.out` |
| `t3_joint.py` | adversarial search for T3 miscoverage (strata, Nelder–Mead) | `t3_joint.out` |
| `reduced.py` | exact size on $\mathcal F_N$; consistency check against the generic dynamic programme | – |
| `t1_exhaustive.py N alpha [G] [frac]` | exhaustive search over $\mathcal F_N$ | `t1_exhaustive.out` (driver `run_exh.sh`) |
| `t1_strata.py N alpha R seed` | full-model strata search plus structured families | `t1_strata.out` (driver `run_strata.sh`) |
| `t2_theta0.py N alpha th0` | reduced-family search for the $\theta_0\ne1/2$ conditional test | `t2_theta0.out` |
| `sign_size.py` | original adversarial search | – |
| `make_tables.py` | builds the tables in Section 3.3 from the `.out` files | – |
| `run_*.sh` | batch drivers (`run_exh3.sh` is the final T1 batch) | – |

## 7. BibTeX

```bibtex
@article{hoeffding1956distribution,
  author  = {Hoeffding, Wassily},
  title   = {On the Distribution of the Number of Successes in Independent Trials},
  journal = {The Annals of Mathematical Statistics},
  volume  = {27},
  number  = {3},
  pages   = {713--721},
  year    = {1956},
  doi     = {10.1214/aoms/1177728178}
}
@article{doerr2018elementary,
  author  = {Doerr, Benjamin},
  title   = {An elementary analysis of the probability that a binomial random variable exceeds its expectation},
  journal = {Statistics \& Probability Letters},
  volume  = {139},
  pages   = {67--74},
  year    = {2018}
}
@article{clopper1934use,
  author  = {Clopper, C. J. and Pearson, E. S.},
  title   = {The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial},
  journal = {Biometrika},
  volume  = {26},
  number  = {4},
  pages   = {404--413},
  year    = {1934}
}
```
