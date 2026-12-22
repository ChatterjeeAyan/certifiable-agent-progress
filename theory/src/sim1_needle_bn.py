"""sim1_needle_bn.py -- Theorem A.5 (general b/n lower bound) checks.

Null P0: each (environment, candidate) independently is '+' w.p. q=p/(p+eps)
(score p+eps on every task) or '-' (score 0).  Every candidate has mu_env=p.
Alternative P_l: candidate l is always '+', so mu_env(l)=p+eps, zero variance.

Converse (all certifiers): K(1-beta-delta) <= delta * q^{-n}.
We compare the minimal eps for power 1 (beta=0) of
  - converse (any valid certifier)
  - Occam product certificate (valid over Model C)
  - Occam Chernoff-kl (valid over Model C)
  - Occam empirical Bernstein, 7L/(3(n-1)) (valid over Model C)
  - instance-specific Sidak test (valid only on this null family)
and run a Monte Carlo of the Sidak and product certifiers to check the
change-of-measure inequality sum_l P_l(S, j=l) <= delta q^{-n}.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq

def klinv_lower(x, c):
    """largest q<=x... i.e. smallest q with kl(x||q)<=c (lower kl inverse)."""
    if c <= 0: return x
    def kl(a, b):
        t = 0.0
        if a > 0: t += a*np.log(a/b)
        if a < 1: t += (1-a)*np.log((1-a)/(1-b))
        return t
    if kl(x, 1e-15) <= c: return 0.0
    return brentq(lambda q: kl(x, q) - c, 1e-15, x - 1e-15) if x > 1e-12 else 0.0

def eps_converse(n, k, p, delta, beta=0.0):
    # n log2(1+eps/p) >= k + log2(1/delta) - log2(1/(1-beta-delta))
    # K=1: no wrong-selection term; K>=2: P_l(S, j!=l) <= delta
    slack = (1-beta) if k == 0 else (1-beta-delta)
    bits = k + np.log2(1/delta) - np.log2(1/slack)
    return p*(2**(bits/n) - 1)

def eps_product(n, k, p, delta):
    bits = k + np.log2(1/delta)
    return p*(2**(bits/n) - 1)          # certifies iff strictly above

def eps_sidak(n, k, p, delta):
    K = 2**k
    qn = 1 - (1-delta)**(1/K)            # need q^n <= qn
    q = qn**(1/n)
    return p/q - p

def eps_kl(n, k, p, delta):
    c = (k*np.log(2) + np.log(1/delta))/n
    f = lambda e: klinv_lower(min(p+e, 1-1e-12), c) - p
    if f(1-p-1e-9) <= 0: return np.nan
    return brentq(f, 1e-9, 1-p-1e-9)

def eps_eb(n, k, p, delta):
    L = k*np.log(2) + np.log(2/delta)
    e = 7*L/(3*(n-1))
    return e if p+e <= 1 else np.nan

rows = []
delta = 0.05
for n in [12, 41, 100, 500]:
    for k in [0, 4, 8, 15, 30]:
        for p in [0.25, 0.5]:
            r = dict(n=n, k=k, p=p, delta=delta,
                     eps_converse=eps_converse(n, k, p, delta),
                     eps_sidak_instance=eps_sidak(n, k, p, delta),
                     eps_occam_product=eps_product(n, k, p, delta),
                     eps_occam_kl=eps_kl(n, k, p, delta),
                     eps_occam_eb=eps_eb(n, k, p, delta))
            r['ratio_product_to_converse'] = r['eps_occam_product']/r['eps_converse']
            r['first_order_bn'] = p*(k*np.log(2)+np.log(1/delta))/n
            rows.append(r)
df = pd.DataFrame(rows)
for c in df.columns:
    if c.startswith('eps') or c.startswith('ratio') or c.startswith('first'):
        df[c] = df[c].astype(float)
df.loc[(df.eps_occam_product + df.p) > 1, 'eps_occam_product'] = np.nan
df.to_csv('sim_v3_out/sim1_thresholds.csv', index=False)

# ---------------- Monte Carlo: change-of-measure inequality ----------------
rng = np.random.default_rng(20261203)
mc = []
for (n, k, p) in [(12, 8, 0.5), (12, 4, 0.5), (41, 15, 0.5)]:
    K = 2**k
    for eps_mult in [0.8, 1.0, 1.25]:
        eps_s = eps_sidak(n, k, p, delta)
        eps = min(eps_s*eps_mult, 1-p)
        q = p/(p+eps)
        R = 20000
        # Sidak certifier: certify iff some candidate is '+' in all n envs; select the first such.
        # Under P0 the number of all-plus candidates ~ Bin(K, q^n).
        allplus0 = rng.binomial(K, q**n, size=R)
        fa_sidak = np.mean(allplus0 > 0)
        # under P_l, candidate l is all-plus; others ~ Bin(K-1, q^n); Sidak selects uniformly among all-plus
        others = rng.binomial(K-1, q**n, size=R)
        p_sel_l = np.mean(1.0/(1+others))               # P_l(S, j=l), Monte Carlo
        lhs = K*p_sel_l                                  # sum over l by symmetry
        lhs_se = K*np.std(1.0/(1+others))/np.sqrt(R)
        x = q**n
        lhs_exact = (1-(1-x)**K)/x                       # K E[1/(1+Bin(K-1,x))], closed form
        rhs = (1-(1-x)**K)*q**(-n)                       # P0(S) q^{-n}: change-of-measure bound
        # product certifier: certifies iff n log2(1+eps/p) > k+log2(1/delta) and some all-plus
        cond = n*np.log2(1+eps/p) > k + np.log2(1/delta)
        fa_prod = fa_sidak if cond else 0.0
        mc.append(dict(n=n, k=k, p=p, eps=eps, q=q, R=R,
                       sidak_false_cert=fa_sidak, sidak_power=1.0,
                       sidak_sum_P_l_select_l_MC=lhs, MC_se=lhs_se, sidak_sum_exact=lhs_exact,
                       P0S_times_q_pow_minus_n=rhs, converse_rhs_delta_q_pow_minus_n=(delta*q**(-n) if fa_sidak<=delta else np.nan),
                       exact_lhs_le_rhs=bool(lhs_exact <= rhs*(1+1e-12)), MC_within_3se=bool(abs(lhs-lhs_exact) <= 3*lhs_se+1e-9),
                       product_certifies=bool(cond), product_false_cert=fa_prod,
                       product_false_cert_bound=delta))
pd.DataFrame(mc).to_csv('sim_v3_out/sim1_mc.csv', index=False)

# ---------------- rate comparison on SWE-bench-like geometry ----------------
# class of needles with parameters (p, sigma^2=p(1-p), rho, m): lower bound = max(A.2, A.5)
rows = []
for n, m, rho in [(12, 42, 0.036), (12, 42, 0.2), (41, 12, 0.036), (200, 10, 0.036)]:
    p = 0.5; s2 = p*(1-p); N = n*m; Deff = 1+(m-1)*rho
    for k in [0, 8, 15, 30]:
        Lam = np.log(1+4*2**k*(1-0.5-delta)**2)
        a2 = rho*s2
        varterm = np.sqrt(s2*Deff*Lam/(2*N))      # C_{1/2}=2, power 1/2
        varterm = varterm if varterm**2 <= a2 else np.nan
        bn = eps_converse(n, k, p, delta, beta=0.5)
        bn = bn if p+bn <= 1 else np.inf   # no needle with p+eps<=1 is certifiable by ANY certifier
        rows.append(dict(n=n, m=m, rho=rho, k=k, lb_variance_A2=varterm, lb_additive_A5=bn,
                         lb_max=np.nanmax([varterm, bn]),
                         ub_eb_leading=np.sqrt(2*s2*Deff*(k*np.log(2)+np.log(2/delta))/N),
                         ub_eb_additive=7*(k*np.log(2)+np.log(2/delta))/(3*(n-1))))
pd.DataFrame(rows).to_csv('sim_v3_out/sim1_rate_swe.csv', index=False)
print(df[df.p == 0.5][['n','k','eps_converse','eps_sidak_instance','eps_occam_product','eps_occam_kl','eps_occam_eb']].round(4).to_string(index=False))
print(pd.DataFrame(mc)[['n','k','eps','sidak_false_cert','sidak_sum_P_l_select_l_MC','sidak_sum_exact','P0S_times_q_pow_minus_n','exact_lhs_le_rhs','MC_within_3se','product_certifies','product_false_cert']].round(4).to_string(index=False))
print(pd.DataFrame(rows).round(4).to_string(index=False))
