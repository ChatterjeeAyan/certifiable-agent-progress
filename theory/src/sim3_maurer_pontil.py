"""sim3_maurer_pontil.py -- check of Maurer & Pontil (2009) Thm 10, eq. (3)-(4),
and of the power bound (A.3) of Theorem A.1(c) that uses eq. (4).

(4): P( sqrt(V_n) > sqrt(E V_n) + sqrt(2 ln(1/beta)/(n-1)) ) <= beta
(3): P( sqrt(E V_n) > sqrt(V_n) + sqrt(2 ln(1/beta)/(n-1)) ) <= beta
V_n = unbiased sample variance of i.i.d. [0,1] variables (E V_n = Var X).
"""
import numpy as np, pandas as pd
rng = np.random.default_rng(31)
R = 200000

def sampler(name):
    if name.startswith('bern'):
        p = float(name.split('_')[1]); return (lambda size: (rng.random(size) < p).astype(float)), p*(1-p), p
    if name == 'uniform': return (lambda size: rng.random(size)), 1/12, 0.5
    if name == 'beta_0.5_0.5': return (lambda size: rng.beta(.5, .5, size)), 1/8, 0.5
    if name == 'beta_2_5': a, b = 2, 5; return (lambda size: rng.beta(a, b, size)), a*b/((a+b)**2*(a+b+1)), a/(a+b)
    if name == 'three_point':  # {0, 0.5, 1} w.p. (0.1, 0.8, 0.1)
        v = np.array([0, .5, 1]); p = np.array([.1, .8, .1])
        return (lambda size: rng.choice(v, size=size, p=p)), float(np.sum(p*(v-.5)**2)), 0.5
    if name == 'point_mass_0.3': return (lambda size: np.full(size, .3)), 0.0, 0.3
    raise ValueError(name)

rows = []
for name in ['bern_0.5', 'bern_0.1', 'bern_0.02', 'uniform', 'beta_0.5_0.5', 'beta_2_5', 'three_point', 'point_mass_0.3']:
    draw, var, mu = sampler(name)
    for n in [2, 3, 5, 12, 41, 200]:
        X = draw((R, n))
        Vn = X.var(axis=1, ddof=1)
        sd = np.sqrt(np.maximum(Vn, 0))
        for beta in [0.1, 0.05, 0.01]:
            r = np.sqrt(2*np.log(1/beta)/(n-1))
            up = np.mean(sd > np.sqrt(var) + r)
            lo = np.mean(np.sqrt(var) > sd + r)
            rows.append(dict(dist=name, n=n, beta=beta, sigma=np.sqrt(var), radius=r,
                             P_upper_eq4=up, P_lower_eq3=lo,
                             upper_ok=bool(up <= beta), lower_ok=bool(lo <= beta),
                             q_1mbeta_of_sd_minus_sigma=float(np.quantile(sd-np.sqrt(var), 1-beta))))
df = pd.DataFrame(rows)
df.to_csv('sim_v3_out/sim3_mp_thm10.csv', index=False)

# ---- power bound (A.3) at a fixed comparator (selection only helps: LCB(hat h) >= LCB(h*)) ----
rows = []
delta = 0.05
for name in ['bern_0.5', 'bern_0.1', 'beta_2_5', 'three_point']:
    draw, var, mu = sampler(name)
    for n in [12, 41, 200]:
        for bbits in [0, 8]:
            Ls = bbits*np.log(2) + np.log(2/delta)
            X = draw((R, n)); Zb = X.mean(1); Vn = X.var(1, ddof=1)
            lcb = Zb - np.sqrt(2*Vn*Ls/n) - 7*Ls/(3*(n-1))
            for beta in [0.1, 0.05]:
                lb = np.log(1/beta); s = np.sqrt(var)
                rhs = mu - s*np.sqrt(2/n)*(np.sqrt(Ls)+np.sqrt(lb)) - 2*np.sqrt(Ls*lb)/np.sqrt(n*(n-1)) - 7*Ls/(3*(n-1)) - 2*lb/(3*n)
                fail = np.mean(lcb < rhs)
                rows.append(dict(dist=name, n=n, b=bbits, beta=beta, P_LCB_below_A3=fail, bound_2beta=2*beta,
                                 ok=bool(fail <= 2*beta), validity_miscoverage=np.mean(lcb > mu)))
dp = pd.DataFrame(rows)
dp.to_csv('sim_v3_out/sim3_A3_power.csv', index=False)
print('eq4 max P/beta:', (df.P_upper_eq4/df.beta).max().round(4), ' all ok:', df.upper_ok.all(),
      '| eq3 max P/beta:', (df.P_lower_eq3/df.beta).max().round(4), ' all ok:', df.lower_ok.all())
print(df.groupby('dist')[['P_upper_eq4', 'P_lower_eq3']].max().round(5).to_string())
print('A3: all ok', dp.ok.all(), ' max fail/(2beta)', (dp.P_LCB_below_A3/dp.bound_2beta).max().round(4),
      ' max miscoverage', dp.validity_miscoverage.max())

# ---- re-derivation ingredients of Thm 10: Lemma 8 identity, Corollary 9, self-bounding constants ----
# Lemma 8 polynomial identity g(X,Y)+g(Y,X) = (X-Y+1)(Y-X+1)(Y-X)^2, checked at 10^6 random points
# (a nonzero bivariate polynomial of degree 4 vanishes on a null set, so exact agreement is conclusive)
rng2 = np.random.default_rng(5)
g = lambda a, b: a**2 - a*b - a**4 - 3*a**2*b**2 + 4*a**3*b
XX, YY = rng2.uniform(-3, 3, 10**6), rng2.uniform(-3, 3, 10**6)
ident = float(np.max(np.abs(g(XX, YY) + g(YY, XX) - (XX-YY+1)*(YY-XX+1)*(YY-XX)**2)))
# and E_X[E_Y(X-Y)^2]^2 = E[X^4 + 3X^2Y^2 - 4X^3Y] expansion (used in Lemma 8) on discrete laws
for _ in range(200):
    v = rng2.random(5); p = rng2.dirichlet(np.ones(5))
    lhs = np.sum(p*np.array([np.sum(p*(x-v)**2) for x in v])**2)
    m1, m2, m3, m4 = [np.sum(p*v**k) for k in (1, 2, 3, 4)]
    rhs = m4 + 3*m2**2 - 4*m3*m1
    assert abs(lhs-rhs) < 1e-12
worst_c9 = -np.inf; worst_sb1 = -np.inf; worst_sb2 = -np.inf
for t in range(20000):
    n = int(rng2.integers(2, 30))
    x = rng2.random(n) if t % 3 else rng2.integers(0, 2, n).astype(float)
    D2 = (x[:, None]-x[None, :])**2
    c9 = np.mean(D2.mean(1)**2) - D2.sum()/(2*n**2)            # Corollary 9: <= 0
    worst_c9 = max(worst_c9, c9)
    Z = n*x.var(ddof=1)                                         # Z = n V_n
    # inf over y in [0,1] of Z(X^{y,k}): quadratic in y, minimized at mean of the others (in [0,1])
    dif = []
    for k in range(n):
        y = np.delete(x, k).mean(); xx = x.copy(); xx[k] = y
        dif.append(Z - n*xx.var(ddof=1))
    dif = np.array(dif)
    worst_sb1 = max(worst_sb1, dif.max() - 1)                  # condition (1): <= 1
    worst_sb2 = max(worst_sb2, np.sum(dif**2) - n/(n-1)*Z)     # condition (2) with a=n/(n-1): <= 0
pd.DataFrame([dict(lemma8_identity_residual=str(ident), cor9_max_violation=worst_c9,
                   selfbound_cond1_max=worst_sb1, selfbound_cond2_max=worst_sb2)]).to_csv('sim_v3_out/sim3_thm10_ingredients.csv', index=False)
print('Lemma 8 identity residual:', ident, '| Cor 9 max:', worst_c9, '| cond(1) max:', worst_sb1, '| cond(2) max:', worst_sb2)
