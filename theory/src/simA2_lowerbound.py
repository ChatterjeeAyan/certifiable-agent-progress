"""Sim A2: tightness of the two-level minimax rate (Theorem A.2 lower bound vs Theorem A.1(b) certifier).
Needle construction of Theorem A.2 at p=1/2: environment type of each candidate is low/high (p -/+ a),
a = sqrt(rho)/2; the needle candidate's high-type probability is 1/2 + eps/(2a) (gain eps in mu_env).
Compares 50%-power gains of: Neyman-Pearson test of P0 vs the needle mixture (upper bound on any
certifier), env-level EB and kl Occam certifiers (bound-maximising selection, b = k bits), and the
exact-chi^2 and closed-form lower bounds. Writes sim_v2_out/simA2_thresholds.csv and simA2_power.csv."""
import numpy as np, pandas as pd, os, sys
from scipy import stats
from scipy.special import logsumexp
from certlib import kl_inv_lower, LN2, eb_lcb
import certlib_v2 as c2

os.makedirs("sim_v2_out", exist_ok=True)
k, DELTA, P = 6, 0.05, 0.5
K = 2 ** k
rng = np.random.default_rng(7)

def draw(R, ncand, n, m, a, w_high):
    T = rng.random((R, ncand, n)) < w_high
    q = np.where(T, P + a, P - a)
    return rng.binomial(m, q).astype(np.int16)

def stats_of(S, m, n, logr):
    Z = S / m
    Zb = Z.mean(-1); V = Z.var(-1, ddof=1)
    Leb = eb_lcb(Zb, V, n, k, DELTA)
    Lkl = kl_inv_lower(Zb, (k * LN2 + np.log(1 / DELTA)) / n)
    llr = logr[S].sum(-1)
    return Leb.max(-1), Lkl.max(-1), llr

def run(n, m, rho, R, neps=30):
    a = np.sqrt(rho) / 2
    s = np.arange(m + 1)
    A = stats.binom.pmf(s, m, P - a); B = stats.binom.pmf(s, m, P + a)
    eps_grid = np.linspace(0, a, neps + 1)[1:]
    # null candidates 1..K-1 (shared across eps), plus null candidate 0 for the NP null distribution
    S_null = draw(R, K - 1, n, m, a, 0.5)
    rows = []
    # NP null: need logr for each eps -> log-likelihood ratio depends on eps; compute per eps
    S0_null = draw(R, 1, n, m, a, 0.5)
    for eps in eps_grid:
        eta = eps / (2 * a)
        logr = np.log(((0.5 - eta) * A + (0.5 + eta) * B) / (0.5 * (A + B)))
        Leb_n, Lkl_n, llr_n = stats_of(S_null, m, n, logr)
        # NP null distribution
        _, _, llr0 = stats_of(S0_null, m, n, logr)
        lam_null = logsumexp(np.concatenate([llr_n, llr0], 1), axis=1) - np.log(K)
        thr = np.quantile(lam_null, 1 - DELTA)
        S_alt = draw(R, 1, n, m, a, 0.5 + eta)
        Leb_a, Lkl_a, llr_a = stats_of(S_alt, m, n, logr)
        lam_alt = logsumexp(np.concatenate([llr_n, llr_a], 1), axis=1) - np.log(K)
        Leb = np.maximum(Leb_n, Leb_a); Lkl = np.maximum(Lkl_n, Lkl_a)
        rows.append(dict(n=n, m=m, rho=rho, eps=eps, a=a,
                         pow_np=np.mean(lam_alt > thr), pow_eb=np.mean(Leb > P), pow_kl=np.mean(Lkl > P),
                         fc_eb_null=np.mean(Leb_n > P)))
    return rows

def thr50(df, col):
    e = df["eps"].values; pw = df[col].values
    idx = np.where(pw >= 0.5)[0]
    if len(idx) == 0: return np.nan
    i = idx[0]
    if i == 0: return e[0] * 0.5 / max(pw[0], 1e-9)
    return e[i - 1] + (0.5 - pw[i - 1]) * (e[i] - e[i - 1]) / (pw[i] - pw[i - 1])

if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    allrows, th = [], []
    for n in [400, 2000]:
        for rho in [0.15, 0.4]:
            for m in [1, 2, 4, 8, 16, 32, 64]:
                Rr = R if n == 400 else max(R // 3, 200)
                rows = run(n, m, rho, Rr); allrows += rows
                df = pd.DataFrame(rows)
                deff = 1 + (m - 1) * rho; N = n * m
                L = k * LN2 + np.log(2 / DELTA)
                th.append(dict(n=n, m=m, rho=rho, Deff=deff, N=N,
                               eps_np=thr50(df, "pow_np"), eps_eb=thr50(df, "pow_eb"), eps_kl=thr50(df, "pow_kl"),
                               lb_exact=c2.lb_eps_env(n, m, rho, k, DELTA, 0.5, exact=True),
                               lb_closed=c2.lb_eps_env(n, m, rho, k, DELTA, 0.5, exact=False),
                               rate_sqrt=np.sqrt(2 * 0.25 * deff * L / N), rate_add=7 * L / (3 * (n - 1)),
                               max_fc_eb_null=df["fc_eb_null"].max(), R=Rr))
                print(th[-1], flush=True)
    pd.DataFrame(allrows).to_csv("sim_v2_out/simA2_power.csv", index=False)
    pd.DataFrame(th).to_csv("sim_v2_out/simA2_thresholds.csv", index=False)
