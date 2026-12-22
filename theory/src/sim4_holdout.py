"""sim4_holdout.py -- Theorem D.1-D.3: full-sample certification at b bits vs a
sealed holdout of fraction phi.

Certificate: exact conditional sign (McNemar-type) test of Delta>0 at level
alpha/2 (the sign part of the paper's post hoc McNemar certificate); with
n01 = 0 it certifies iff n10 >= ceil(b + log2(2/delta)).
Full sample: N tasks, alpha = delta 2^{-b}.  Holdout: phi N tasks, alpha = delta.
Power is computed exactly by conditioning on the number of discordant tasks.
"""
import numpy as np, pandas as pd, math
from scipy.stats import norm, binom, poisson, gamma, hypergeom
from scipy.optimize import brentq

delta = 0.05
c = np.log2(2/delta)

# ---------------- (A) Gaussian asymptotic break-even ----------------
def b_star_gauss(phi, beta, d=delta):
    zd, zb = norm.isf(d), norm.isf(beta)
    return np.log2(d) - np.log2(norm.sf((zd+zb)/np.sqrt(phi) - zb))

def b_star_chernoff(phi, beta, d=delta):
    l = np.log(1/d); zb = norm.isf(beta)
    return (((np.sqrt(2*l)+zb)/np.sqrt(phi) - zb)**2/2 - l)/np.log(2)

def b_star_poisson(phi, beta, d=delta):
    """clean-wins regime (p01=0), N->inf, Np=lambda: full certifies iff Poi(lambda)>=kF, holdout iff Poi(phi lambda)>=kH.
    returns the largest real b such that lambda_F(beta) <= lambda_H(beta)."""
    cc = np.log2(2/d); kH = math.ceil(cc - 1e-12)
    lamH = gamma.ppf(1-beta, kH)/phi
    kF = kH
    while gamma.ppf(1-beta, kF+1) <= lamH: kF += 1
    return kF - cc, kF, kH, lamH        # any b with ceil(b+c) <= kF, i.e. b <= kF - c

rows = []
for phi in [0.2, 0.3, 0.5, 268/541, 0.7]:
    for beta in [0.5, 0.2, 0.1]:
        bp, kF, kH, lamH = b_star_poisson(phi, beta)
        rows.append(dict(phi=phi, beta=beta, b_star_gaussian=b_star_gauss(phi, beta),
                         b_star_gaussian_halfdelta=b_star_gauss(phi, beta, delta/2) + 0.0,
                         b_star_chernoff_scale=b_star_chernoff(phi, beta),
                         b_star_cleanwins_poisson=bp, kF_max=kF, kH=kH, lambda_H=lamH))
dA = pd.DataFrame(rows)
dA.to_csv('sim_v3_out/sim4a_breakeven_formulas.csv', index=False)

# ---------------- (B) exact finite-N power, sign test at alpha/2 ----------------
def crit_table(nmax, a):
    """w_crit[nd] = smallest w with P(Bin(nd,1/2)>=w) <= a (nd+1 if none); vectorized, log-space."""
    nd = np.arange(nmax+1)
    w = binom.isf(a, nd, 0.5).astype(int) + 1          # candidate
    w = np.minimum(np.maximum(w, 0), nd+1)
    la = np.log(a)
    # fix possible off-by-one from floating point: step down while still valid, up while invalid
    for _ in range(3):
        down_ok = (w-1 >= 0) & (binom.logsf(w-2, nd, 0.5) <= la)
        w = np.where(down_ok, w-1, w)
        up_need = (w <= nd) & (binom.logsf(w-1, nd, 0.5) > la)
        w = np.where(up_need, w+1, w)
    # where even w=nd fails, no certification possible: nd*log(1/2) > log a
    w = np.where(nd*np.log(0.5) > la, nd+1, w)
    return w

def _check_crit():
    for nmax, a in [(60, 0.025), (60, 0.025*2**-3.585), (200, 1e-12)]:
        wv = crit_table(nmax, a)
        for nd in range(nmax+1):
            ws = [w for w in range(nd+1) if binom.sf(w-1, nd, 0.5) <= a]
            assert wv[nd] == (ws[0] if ws else nd+1), (nmax, a, nd, wv[nd], ws[:1])
_check_crit()

_crit_cache = {}
def power(N, p10, p01, bits):
    a = delta*2.0**(-bits)/2
    key = (N, round(bits, 9))
    if key not in _crit_cache: _crit_cache[key] = crit_table(N, a)
    wc = _crit_cache[key]
    pd_ = p10 + p01
    nd = np.arange(N+1)
    pnd = binom.pmf(nd, N, pd_)
    th = p10/pd_ if pd_ > 0 else 0.5
    pw = binom.sf(wc-1, nd, th)
    return float(np.sum(pnd*pw))

def delta_for_power(N, p01, bits, target, base=0.0):
    """smallest gain Delta=p10-p01 (p10 = p01+Delta) with power >= target."""
    f = lambda D: power(N, p01+D, p01, bits) - target
    hi = 1 - 2*p01 - 1e-9
    if f(hi) < 0: return np.nan
    return brentq(f, 1e-7, hi, xtol=1e-7)

def b_break_even(N, phi, p01, target):
    NH = int(round(phi*N))
    dH = delta_for_power(NH, p01, 0.0, target)
    g = lambda b: delta_for_power(N, p01, b, target) - dH
    if g(0) > 0: return np.nan, dH
    hi = 60.0
    while g(hi) < 0: hi *= 2
    # g is a step function in b (discrete tests); bisection gives the jump location
    lo = 0.0
    for _ in range(30):
        mid = (lo+hi)/2
        if g(mid) <= 0: lo = mid
        else: hi = mid
    return lo, dH

rows = []
for N in [541, 2000, 10000]:
    for p01 in [0.0, 0.01, 0.05, 0.15]:
        for phi in [268/541, 0.3]:
            for beta in [0.5, 0.2]:
                bstar, dH = b_break_even(N, phi, p01, 1-beta)
                rows.append(dict(N=N, p01=p01, phi=phi, beta=beta, b_break_even_exact=bstar,
                                 gain_needed_holdout=dH,
                                 gauss_asymptote_alpha_over_2=b_star_gauss(phi, beta, delta/2),
                                 poisson_cleanwins=b_star_poisson(phi, beta)[0]))
dB = pd.DataFrame(rows)
dB.to_csv('sim_v3_out/sim4b_exact_breakeven.csv', index=False)

# ---------------- (C) coding-study geometry: clean-wins counts ----------------
N, NH = 541, 268
kH = math.ceil(c - 1e-12)
rows = []
for bits in [0, 3.585, 4.585, 39.9, 331.0, 337.0]:
    kF = math.ceil(bits + c - 1e-12)
    # minimal clean-win rate for 50%/80% power (p01=0)
    out = dict(bits=bits, kF_full=kF, kH_holdout=kH)
    for tgt in [0.5, 0.8]:
        pF = brentq(lambda p: binom.sf(kF-1, N, p) - tgt, 1e-9, 1-1e-9) if kF <= N else np.nan
        pH = brentq(lambda p: binom.sf(kH-1, NH, p) - tgt, 1e-9, 1-1e-9)
        out[f'clean_win_rate_full_{int(tgt*100)}'] = pF
        out[f'clean_win_rate_holdout_{int(tgt*100)}'] = pH
        out[f'full_better_{int(tgt*100)}'] = bool(pF < pH)
    # conditional on observing n10 = kF clean wins in the full pool: P(holdout certifies | n10) over random splits
    out['P_holdout_cert_given_n10_eq_kF'] = float(hypergeom.sf(kH-1, N, kF, NH)) if kF <= N else np.nan
    rows.append(out)
dC = pd.DataFrame(rows)
cond = pd.DataFrame([dict(n10=k, full_certifies_b3585=bool(k >= math.ceil(3.585+c)),
                          P_holdout_certifies=float(hypergeom.sf(kH-1, N, k, NH))) for k in range(5, 21)])
dC.to_csv('sim_v3_out/sim4c_cleanwins_coding.csv', index=False)
cond.to_csv('sim_v3_out/sim4c_conditional_holdout.csv', index=False)

# ---------------- (D) selection: K=12 knob configs, structured vs LM price ----------------
rng = np.random.default_rng(541)
R = 20000
N = 541; NH = 268; N1 = N - NH
K = 12
# per-task discordance with the default: config 0 is best
p10 = np.array([0.030] + [0.012]*11); p01 = np.array([0.002] + [0.006]*11)
rowsD = []
for scale in [0.5, 0.75, 1.0, 1.5, 2.0]:
    q10 = p10*scale; q01 = p01
    # simulate task-level categorical outcomes independently per config (independent candidates)
    u = rng.random((R, K, N))
    win = u < q10[None, :, None]; loss = (u >= q10[None, :, None]) & (u < (q10+q01)[None, :, None])
    W1 = win[:, :, :N1].sum(2); L1 = loss[:, :, :N1].sum(2)
    W2 = win[:, :, N1:].sum(2); L2 = loss[:, :, N1:].sum(2)
    Wf = W1 + W2; Lf = L1 + L2
    def cert(W, Lo, bits):
        a = delta*2.0**(-bits)/2
        nd = W + Lo
        return binom.sf(W-1, nd, 0.5) <= a
    res = dict(gain_scale=scale, true_gain_best=q10[0]-q01[0])
    for name, bits in [('structured_3.585', np.log2(K)), ('LM_text_331', 331.0)]:
        # full sample, bound-maximizing: certify if any config certifies at its price (all same price here)
        c_all = cert(Wf, Lf, bits)
        res[f'full_{name}_power'] = c_all.any(1).mean()
        res[f'full_{name}_certifies_other_config_only'] = (c_all[:, 1:].any(1) & ~c_all[:, 0]).mean()  # other configs also have positive gain here
    sel = np.argmax(W1 - L1 + 1e-6*rng.random((R, K)), 1)
    cH = cert(W2[np.arange(R), sel], L2[np.arange(R), sel], 0.0)
    res['holdout_select_best_rate'] = (sel == 0).mean()
    res['holdout_power'] = cH.mean()
    rowsD.append(res)
dD = pd.DataFrame(rowsD)
dD.to_csv('sim_v3_out/sim4d_selection_structured_vs_LM.csv', index=False)

pd.set_option('display.width', 250)
print(dA.round(3).to_string(index=False)); print(dB.round(3).to_string(index=False))
print(dC.round(4).to_string(index=False)); print(cond.round(3).to_string(index=False)); print(dD.round(3).to_string(index=False))

# ---------------- (E) Prop. split exact-tail values converge to b*_G(1/2, 1/2) ----------------
from scipy.stats import beta as _beta
def _cpl(k, n, a): return _beta.ppf(a, k, n-k+1)
rowsE = []
for N in [100, 500, 2000, 10000, 100000]:
    t = _cpl(0.3*N, N/2, delta)
    rowsE.append(dict(N=N, b_star_exact_tail_x06=brentq(lambda bb: _cpl(0.6*N, N, delta*2**-bb) - t, 0, 30),
                      b_star_gauss_limit=b_star_gauss(0.5, 0.5)))
dE = pd.DataFrame(rowsE); dE.to_csv('sim_v3_out/sim4e_propsplit_convergence.csv', index=False)
print(dE.round(3).to_string(index=False))
