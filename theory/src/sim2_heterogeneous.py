"""sim2_heterogeneous.py -- Theorems B.4-B.6 (heterogeneous repository gains).

(a) i.i.d. gain law G: exact distribution of S_n = sum_j ln(1+lam* D_j);
    product achievability, NP converse A_beta against the extremal null
    F*_G = G/(1+lam* x) (+ mass at -1 when lam*=1), quantile gap bound,
    universal (Dirichlet(1/2,1/2)) mixture certificate, Monte Carlo checks of
    the change-of-measure identity and of product validity under F*_G.
(b) pointwise: alpha*(d) = max_F P_F(U(d)) for monotone permutation-invariant
    tests at n=12, compared with prod(1+d)^{-1} and (1+max d)^{-n}.
(c) binary single-run outcomes: c_m(eps) = max_g P(Bin(m,g)>=ceil(eps m))/(1+g).
"""
import numpy as np, pandas as pd, itertools, math
from scipy.stats import binom
from scipy.special import gammaln, betaln
from scipy.optimize import minimize, minimize_scalar

delta = 0.05
LOG2 = np.log(2)

# ------------------------------------------------------------------ (a)
def lam_star(vals, probs):
    f = lambda lam: -np.sum(probs*np.log1p(lam*vals))
    if np.all(vals >= 0): return 1.0
    if np.any(vals <= -1): pass
    elif np.sum(probs*vals/(1+vals)) >= 0: return 1.0      # boundary maximizer (KKT at lambda=1)
    r = minimize_scalar(f, bounds=(0, 1), method='bounded', options={'xatol': 1e-12})
    return float(r.x)

def compositions(n, r):
    # all count vectors of length r summing to n
    for c in itertools.combinations(range(n+r-1), r-1):
        a = np.diff((-1,)+c+(n+r-1,)) - 1
        yield a

def sdot(cnts, vals, lam=1.0):
    """sum_j ln(1+lam*d_j) over count vectors; -inf if any count sits on a value with 1+lam*d=0."""
    with np.errstate(divide='ignore'):
        lv = np.log1p(lam*np.asarray(vals, float))
    fin = np.isfinite(lv)
    out = cnts[:, fin] @ lv[fin]
    bad = (cnts[:, ~fin] > 0).any(1) if (~fin).any() else np.zeros(len(cnts), bool)
    out = out.astype(float); out[bad] = -np.inf
    return out

def law_of_counts(n, probs):
    cnts = np.array(list(compositions(n, len(probs))))
    logp = gammaln(n+1) - gammaln(cnts+1).sum(1) + (cnts*np.log(np.maximum(probs, 1e-300))).sum(1)
    return cnts, np.exp(logp)

def mixture_log_wealth(cnts, vals):
    # log of int_0^1 prod_j (1+lam d_j) dBeta(1/2,1/2)(lam), numerically on a grid (Gauss-Jacobi via substitution)
    th = (np.arange(4000)+0.5)/4000*np.pi/2          # lam = sin^2(th), dBeta(1/2,1/2)= (2/pi) dth
    lam = np.sin(th)**2
    lw = cnts @ np.log1p(np.outer(vals, lam))         # (#types, grid)
    mx = lw.max(1, keepdims=True)
    return (mx[:, 0] + np.log(np.mean(np.exp(lw-mx), 1)))

def analyse_G(name, vals, probs, n, beta):
    vals = np.asarray(vals, float); probs = np.asarray(probs, float)
    ls = lam_star(vals, probs)
    cnts, pr = law_of_counts(n, probs)
    S = sdot(cnts, vals, ls)
    S1 = sdot(cnts, vals, 1.0)                     # lambda = 1 product
    order = np.argsort(-S)
    # product with lam* (oracle) certifies iff S >= ln(1/alpha); power>=1-beta iff ln(1/alpha) <= s'_beta
    def upper_quantile(Sv, w):
        o = np.argsort(-Sv); cw = np.cumsum(w[o])
        i = np.searchsorted(cw, 1-beta-1e-12)
        return Sv[o][i]                               # largest s with P(S>=s)>=1-beta
    s_prod_oracle = upper_quantile(S, pr)
    s_prod1 = upper_quantile(S1, pr)
    LMW = mixture_log_wealth(cnts, vals)
    s_mix = upper_quantile(LMW, pr)
    # NP converse: A_beta = min E[phi e^{-S}] s.t. E phi >= 1-beta (fill from largest S)
    Ss, ws = S[order], pr[order]
    cw = np.cumsum(ws); i = np.searchsorted(cw, 1-beta-1e-15)
    A = np.sum(ws[:i]*np.exp(-Ss[:i])) + (1-beta-(cw[i-1] if i > 0 else 0))*np.exp(-Ss[i])
    # quantile gap bound: min_eta (s_{beta+eta} - s'_beta)/ln2 + log2(1/eta)
    o2 = np.argsort(S); cw2 = np.cumsum(pr[o2])
    best = np.inf
    for eta in np.linspace(0.005, 1-beta-0.005, 200):
        j = np.searchsorted(cw2, beta+eta-1e-12); s_q = S[o2][min(j, len(S)-1)]
        best = min(best, (s_q - s_prod_oracle)/LOG2 + np.log2(1/eta))
    return dict(G=name, n=n, beta=beta, lam_star=ls,
                mean_log2_gain_x_n=n*np.sum(probs*np.log2(1+ls*vals)),
                b_product_lam1=s_prod1/LOG2 - np.log2(1/delta),
                b_product_oracle_lam=s_prod_oracle/LOG2 - np.log2(1/delta),
                b_universal_mixture=s_mix/LOG2 - np.log2(1/delta),
                b_converse_any_certifier=np.log2(1/A) - np.log2(1/delta),
                gap_bits=np.log2(1/A) - s_prod_oracle/LOG2,
                gap_bound_quantile=best,
                mixture_regret_bound_bits=0.5*np.log2(n+1)+1)

Gs = {
  'const_0.5': ([0.5], [1.0]),
  'two_point_0_1': ([0.0, 1.0], [0.5, 0.5]),
  'swe_like': ([0.0, 0.05, 0.15, 0.5], [0.3, 0.3, 0.3, 0.1]),
  'skewed_0.1_0.9': ([0.1, 0.9], [0.8, 0.2]),
  'mixed_sign': ([-0.2, 0.3], [0.3, 0.7]),
  'mixed_sign_heavy': ([-1.0, 0.1, 0.6], [0.05, 0.6, 0.35]),
}
rows = []
for name, (v, p) in Gs.items():
    for n in [12, 41, 100]:
        for beta in [0.5, 0.2]:
            rows.append(analyse_G(name, v, p, n, beta))
dfa = pd.DataFrame(rows)
dfa.to_csv('sim_v3_out/sim2a_iid_gains.csv', index=False)

# Exact checks (enumeration over count vectors): F*_G is in H0, the change-of-measure
# identity P_F*(R, all D in supp G) = E_G[1_R e^{-S}], and product validity under F*_G.
ex = []
for name, (v, p) in Gs.items():
    v = np.asarray(v, float); p = np.asarray(p, float)
    ls = lam_star(v, p)
    w = p/(1+ls*v)
    vals_F = list(v); probs_F = list(w)
    if ls == 1.0 and w.sum() < 1 - 1e-15:
        vals_F.append(-1.0); probs_F.append(1-w.sum())
    vals_F = np.array(vals_F); probs_F = np.array(probs_F)
    n = 12
    cF, pF = law_of_counts(n, probs_F)
    cG, pG = law_of_counts(n, p)
    SG = sdot(cG, v, ls); S1G = sdot(cG, v, 1.0)
    S1F = sdot(cF, vals_F, 1.0)
    SF = sdot(cF, vals_F, ls)
    inG = np.ones(len(cF), bool) if len(vals_F) == len(v) else (cF[:, -1] == 0)
    for b in [0, 2, 4, 8]:
        alpha = delta*2**(-b)
        t = np.log(1/alpha)
        # region R = {product (lambda=1) certifies}; for lam*<1 also check R' = {S_lam* >= t}
        lhs = np.sum(pF[(S1F >= t) & inG])
        rhs = np.sum(pG[S1G >= t]*np.exp(-SG[S1G >= t]))
        lhs2 = np.sum(pF[(SF >= t) & inG]); rhs2 = np.sum(pG[SG >= t]*np.exp(-SG[SG >= t]))
        ex.append(dict(G=name, lam_star=ls, total_mass_F=probs_F.sum(), mean_F=float(np.sum(vals_F*probs_F)),
                       n=n, b=b, alpha=alpha, product_false_cert_under_Fstar=float(np.sum(pF[S1F >= t])),
                       valid=bool(np.sum(pF[S1F >= t]) <= alpha + 1e-15),
                       lhs_PF_R_in_suppG=float(lhs), rhs_EG_1R_exp_minus_S=float(rhs),
                       identity_abs_err=float(abs(lhs-rhs)),
                       oracle_product_false_cert=float(np.sum(pF[SF >= t])), identity2_abs_err=float(abs(lhs2-rhs2))))
dfm = pd.DataFrame(ex)
dfm.to_csv('sim_v3_out/sim2a_exact_checks.csv', index=False)

# ------------------------------------------------------------------ (b) pointwise alpha*(d)
def P_upper(w_levels, w_minus, counts_req, n):
    """P(#{X>=v_i} >= c_i for all i), levels sorted descending, X=v_i w.p. w_i, X=-1 w.p. w_minus."""
    r = len(w_levels)
    f = np.full(n+1, -np.inf); f[0] = 0.0          # log-weights: sum prod w^a / prod a!
    for i in range(r):
        g = np.full(n+1, -np.inf)
        lw = np.log(max(w_levels[i], 1e-300))
        for t in range(n+1):
            if f[t] == -np.inf: continue
            for a in range(0, n-t+1):
                val = f[t] + a*lw - gammaln(a+1)
                g[t+a] = np.logaddexp(g[t+a], val)
        g[:counts_req[i]] = -np.inf
        f = g
    tot = -np.inf
    for t in range(n+1):
        if f[t] == -np.inf: continue
        tot = np.logaddexp(tot, f[t] + gammaln(n+1) - gammaln(n-t+1) + (n-t)*np.log(max(w_minus, 1e-300)) if n > t else f[t] + gammaln(n+1))
    return tot

def alpha_star(d, starts=12, rng=None):
    d = np.sort(np.asarray(d))[::-1]
    n = len(d)
    levels = np.unique(d)[::-1]
    creq = np.array([np.sum(d >= v) for v in levels])
    r = len(levels)
    best = -np.inf
    def negobj(z):
        # z -> w via softmax over r+1 (last = slack mass), then scale to satisfy sum w(1+v) <= 1
        e = np.exp(z - z.max()); e = e/e.sum()
        w = e[:r]
        s = np.sum(w*(1+levels))
        if s > 1: w = w/s
        wm = 1 - w.sum()
        if wm < 0: return 1e6
        return -P_upper(w, wm, creq, n)
    rng = rng or np.random.default_rng(0)
    for s in range(starts):
        z0 = rng.normal(size=r+1) if s else np.concatenate([np.log(1/(n*(1+levels))*np.array([np.sum(d == v) for v in levels])), [0.0]])
        res = minimize(negobj, z0, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-7, fatol=1e-10))
        best = max(best, -res.fun)
    return best   # natural log of alpha*

def gamma_star_bits(d):
    """rigorous converse excess via consecutive-block rounding-up + type-class probability (DP)."""
    a = np.sort(np.log2(1+np.asarray(d)))           # ascending
    n = len(a)
    # cost of block [i,j): rounding up to a[j-1] + (k log2 k - log2 k!) term; total adds log2(n^n/n!)
    def blk(i, j):
        k = j - i
        return np.sum(a[j-1]-a[i:j]) - (k*np.log2(k) - gammaln(k+1)/LOG2)
    D = np.full(n+1, np.inf); D[0] = 0
    for j in range(1, n+1):
        D[j] = min(D[i] + blk(i, j) for i in range(j))
    return D[n] + (n*np.log2(n) - gammaln(n+1)/LOG2)

rng = np.random.default_rng(11)
prow = []
n = 12
cases = {'const_0.5': [0.5]*n, 'one_1_rest_0': [1.0]+[0.0]*(n-1), 'half_1_half_0': [1.0]*6+[0.0]*6,
         'linear_0.05_to_0.6': list(np.linspace(0.05, 0.6, n)), 'two_level_0.2_0.8': [0.2]*8+[0.8]*4}
for t in range(6):
    cases[f'beta_rand_{t}'] = list(np.round(rng.beta(1.2, 3.0, size=n), 3))
for name, d in cases.items():
    la = alpha_star(d, rng=np.random.default_rng(1))
    S = np.sum(np.log2(1+np.asarray(d)))
    prow.append(dict(case=name, n=n, d=' '.join(f'{x:.3f}' for x in d),
                     sum_log2_1pd=S, log2_inv_alpha_star_mono=-la/LOG2,
                     excess_over_product_bits=-la/LOG2 - S,
                     gamma_star_bound_bits=gamma_star_bits(d),
                     B1_cap_n_log2_1pmax=n*np.log2(1+max(d)),
                     b_product=S-np.log2(1/delta), b_mono_exact=-la/LOG2-np.log2(1/delta)))
dfb = pd.DataFrame(prow)
dfb.to_csv('sim_v3_out/sim2b_pointwise_monotone.csv', index=False)

# ------------------------------------------------------------------ (c) binary single-run converse
crow = []
for eps in [0.1, 0.25, 0.5, 1.0]:
    for m in [1, 2, 5, 10, 42, 100, 500, 2000]:
        k = math.ceil(eps*m - 1e-12)
        r = minimize_scalar(lambda g: -binom.sf(k-1, m, g)/(1+g), bounds=(eps, 1), method='bounded', options={'xatol': 1e-10})
        gs = np.linspace(eps, 1, 2001); vals = binom.sf(k-1, m, gs)/(1+gs)
        cm = max(-r.fun, vals.max())
        crow.append(dict(eps=eps, m=m, c_m=cm, fractional_limit=1/(1+eps),
                         loss_bits_per_env=np.log2(1/((1+eps)*cm)),
                         loss_bits_n12=12*np.log2(1/((1+eps)*cm)),
                         b_cap_binary_n12=12*np.log2(1/cm)-np.log2(1/delta),
                         b_cap_fractional_n12=12*np.log2(1+eps)-np.log2(1/delta)))
dfc = pd.DataFrame(crow)
dfc.to_csv('sim_v3_out/sim2c_binary_converse.csv', index=False)

pd.set_option('display.width', 250)
print(dfa.round(3).to_string(index=False))
print(dfm.to_string(index=False))
print(dfb.drop(columns=['d']).round(3).to_string(index=False))
print(dfc.round(4).to_string(index=False))
