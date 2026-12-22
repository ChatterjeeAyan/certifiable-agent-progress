"""Independent Monte Carlo checks (no import of certlib/certbounds).
 (1) simB exactness cell: exact false-certification probability of T_prod on the extremal two-point
     instance, reproduction of the stored stream, and fresh-stream Monte Carlo.
 (2) simB coverage: miscoverage of the product LCB on the 24 Beta instances, fresh stream.
 (3) Betting bound: miscoverage P(avg capital at the true mean >= 1/alpha) on Beta / two-point / paired instances.
Writes mc_simB_exactness.csv, mc_simB_coverage.csv, mc_betting_coverage.csv."""
import numpy as np, pandas as pd, sys
from scipy import stats
sys.path.insert(0, ".")
import indep_bounds as ib

D = 0.05
def bstar(eps, n): return n * np.log2(1 + eps) - np.log2(1 / D)

# ---------------------------------------------------------------- (1)
stored = pd.read_csv("src/simB_exactness.csv")
rows = []
# (1a) reproduce stored stream: default_rng(11); the frontier block draws nothing; loop order as in simB_sharpness.py
rng = np.random.default_rng(11); M = 2_000_000
repro = {}
for n, eps in [(6, 1.0), (6, 0.5), (8, 0.5), (10, 0.3), (12, 0.25)]:
    bs = bstar(eps, n)
    for b in [bs - 0.5, bs - 1e-6, bs + 0.25]:
        if b < 0: continue
        X = np.where(rng.random((M, n)) < 1 / (1 + eps), eps, -1.0)
        cert = np.log2(1 + X).sum(1) >= b + np.log2(1 / D) - 1e-12 if False else None
        with np.errstate(divide="ignore"):
            cap = np.log2(1 + X).sum(1)
        fc = float((cap >= b + np.log2(1 / D) - 1e-12).mean())
        repro[(n, eps, round(b, 6))] = fc
# (1b) exact probabilities and fresh streams
for _, s in stored.iterrows():
    n, eps, b = int(s.n), float(s.eps), float(s.bits)
    alpha = D * 2.0 ** -b
    certifies_at_all_eps = n * np.log2(1 + eps) >= b + np.log2(1 / D)
    p_exact = (1 + eps) ** (-n) if certifies_at_all_eps else 0.0     # any D_j=-1 makes the product 0
    fresh = []
    for seed in range(10):                                            # 10 independent fresh streams, M=2e6 each
        g = np.random.Generator(np.random.SFC64(1000 + seed))
        k = 0
        for _ in range(4):
            Xp = g.random((M // 4, n)) < 1 / (1 + eps)
            k += int(Xp.all(1).sum()) if certifies_at_all_eps else 0
        fresh.append(k / M)
    fresh = np.array(fresh)
    se_exact = np.sqrt(p_exact * (1 - p_exact) / M)
    rows.append(dict(n=n, eps=eps, bits=b, bstar=s.bstar, alpha=alpha, p_exact=p_exact,
                     p_exact_minus_alpha=p_exact - alpha,
                     stored_mc=s.false_cert_rate, stored_se=s.mc_se,
                     reproduced_mc_same_stream=repro[(n, eps, round(b, 6))],
                     z_stored_vs_exact=(s.false_cert_rate - p_exact) / se_exact if se_exact > 0 else np.nan,
                     fresh_mean_10x2e6=fresh.mean(), fresh_min=fresh.min(), fresh_max=fresh.max(),
                     z_fresh_pooled_vs_exact=(fresh.mean() - p_exact) / (se_exact / np.sqrt(10)) if se_exact > 0 else np.nan,
                     frac_fresh_above_alpha=float((fresh > alpha).mean())))
E = pd.DataFrame(rows); E.to_csv("mc_simB_exactness.csv", index=False)
print(E.round(6).to_string())
# probability that a single 2e6-replication estimate exceeds the truth by >= 2.30 s.e.
z = E.loc[E.p_exact > 0, "z_stored_vs_exact"].values
print("z of stored cells vs exact:", np.round(z, 3), "chi2 =", round(float((z ** 2).sum()), 3),
      "df =", len(z), "p =", round(float(stats.chi2.sf((z ** 2).sum(), len(z))), 4),
      "one-sided P(Z>=2.30) =", round(float(stats.norm.sf(2.30)), 4))

# ---------------------------------------------------------------- (2)
sc = pd.read_csv("src/simB_coverage.csv"); sc = sc[sc.note.isna()]
g = np.random.Generator(np.random.SFC64(20261203)); R = 200_000; rows = []
for _, s in sc.iterrows():
    n, b, aa, bb = int(s.n), float(s.bits), float(s.beta_a), float(s.beta_b)
    alpha = D * 2.0 ** -b; mu = 2 * aa / (aa + bb) - 1
    Dm = 2 * g.beta(aa, bb, (R, n)) - 1
    L = ib.product_lcb(Dm, alpha)
    mis = float((L > mu).mean())
    se = np.sqrt(max(mis, 1 / R) * (1 - mis) / R)
    rows.append(dict(n=n, bits=b, beta_a=aa, beta_b=bb, alpha=alpha, delta_env=mu, stored_miscoverage=s.miscoverage,
                     indep_miscoverage=mis, indep_se=se, diff=mis - s.miscoverage,
                     z_diff=(mis - s.miscoverage) / np.sqrt(se ** 2 + max(s.miscoverage, 1 / R) * (1 - s.miscoverage) / R),
                     indep_le_alpha=mis <= alpha))
SC = pd.DataFrame(rows); SC.to_csv("mc_simB_coverage.csv", index=False)
print(SC.round(6).to_string())

# ---------------------------------------------------------------- (3) betting coverage
def capital_at(Xr, m, alpha, P, g, conv="prev"):
    """Xr: (R, n) samples; returns log of ordering-averaged capital at m (identity + P-1 random orders)."""
    R_, n = Xr.shape
    idx = np.empty((R_, P, n), dtype=np.int32); idx[:, 0, :] = np.arange(n)
    if P > 1:
        idx[:, 1:, :] = np.argsort(g.random((R_, P - 1, n)), axis=-1)
    X = np.take_along_axis(Xr[:, None, :].repeat(P, 1), idx, axis=-1)          # (R, P, n)
    lnA = np.log(1 / alpha); logK = np.zeros((R_, P))
    s2 = np.full((R_, P), 0.25); mu_prev = np.full((R_, P), 0.5); sx = np.zeros((R_, P)); ssq = np.zeros((R_, P))
    capm = ib.C_TRUNC / max(m, 1e-300)
    for t in range(1, n + 1):
        xt = X[..., t - 1]
        lam = np.minimum(np.sqrt(2 * lnA / (s2 * t * np.log1p(t))), capm)
        logK += np.log1p(lam * (xt - m))
        sx += xt; mu_t = (0.5 + sx) / (t + 1)
        ssq += (xt - (mu_t if conv == "wsr" else mu_prev)) ** 2
        s2 = (0.25 + ssq) / (t + 1); mu_prev = mu_t
    mx = logK.max(1)
    return mx + np.log(np.exp(logK - mx[:, None]).mean(1))

g = np.random.Generator(np.random.SFC64(777)); rows = []
cases = []
for n in [12, 41]:
    for (aa, bb) in [(2, 2), (5, 1), (0.5, 0.5), (1, 3)]:
        cases.append(("env Beta", n, 200, aa, bb))
    for p in [0.5, 0.9]:
        cases.append(("env two-point {0,1}", n, 200, p, None))
for (p10, p01) in [(0.1, 0.1), (0.05, 0.05), (0.2, 0.2)]:
    cases.append(("task paired {0,1/2,1}", 500, 20, p10, p01))
for kind, n, P, a1, a2 in cases:
    for b in [0, 8]:
        alpha = D * 2.0 ** -b
        Rr = 20000 if n <= 41 else 4000
        if kind == "env Beta":
            X = g.beta(a1, a2, (Rr, n)); mu = a1 / (a1 + a2)
        elif kind.startswith("env two"):
            X = (g.random((Rr, n)) < a1).astype(float); mu = a1
        else:
            u = g.random((Rr, n)); X = np.where(u < a1, 1.0, np.where(u < a1 + a2, 0.0, 0.5)); mu = 0.5 + (a1 - a2) / 2
        k = 0; done = 0
        for ch in range(0, Rr, 1000):
            lk = capital_at(X[ch:ch + 1000], mu, alpha, P, g)
            k += int((lk >= np.log(1 / alpha)).sum()); done += len(lk)
        mis = k / done
        rows.append(dict(case=kind, n=n, n_orderings=P, par1=a1, par2=a2, mean=mu, bits=b, alpha=alpha, R=done,
                         miscoverage=mis, se=np.sqrt(max(mis, 1 / done) * (1 - mis) / done), le_alpha=mis <= alpha))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("mc_betting_coverage.csv", index=False)
