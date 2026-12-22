"""Sim A1: coverage and width of task- and environment-level certificates under adaptive selection
in a two-level (environment x task) Bernoulli model with controlled intra-environment correlation rho.
Writes sim_v2_out/simA1_coverage.csv."""
import numpy as np, pandas as pd, itertools, os, sys
from certlib import kl_inv_lower, LN2
import certlib_v2 as c2

os.makedirs("sim_v2_out", exist_ok=True)
K, BITS, DELTA, P0 = 64, 6.0, 0.05, 0.5
R = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(20261202)

def one_setting(rho, n, m, R):
    # env success mu_{e,c} = P0 + d_c + a_s s_e + a_i t_{e,c}; s,t Rademacher; split rho half shared / half interaction
    a_tot = np.sqrt(rho * P0 * (1 - P0)); a_s = a_i = a_tot / np.sqrt(2)
    out = {k: [] for k in ["cov_task_kl", "cov_task_bw", "cov_task_naive", "cov_env_kl", "cov_env_eb",
                           "cov_env_from_task", "w_task_kl", "w_task_bw", "w_env_kl", "w_env_eb",
                           "rho_hat", "mu_task_sel", "mu_env_sel"]}
    for r in range(R):
        d = rng.normal(0, 0.02, K)
        s = rng.choice([-1, 1], n); t = rng.choice([-1, 1], (K, n))
        mu = np.clip(P0 + d[:, None] + a_s * s[None, :] + a_i * t, 0.01, 0.99)   # (K, n)
        mu_task = mu.mean(1)
        mu_env = np.clip(P0 + d, 0.01, 0.99) if rho < 0.9 else mu_task  # exact (no clipping active for rho<=.4)
        # pairs: multinomial over (11, discordant, 00) for m/2 pairs per (c,e)
        p11 = mu ** 2; pd_ = 2 * mu * (1 - mu); p00 = (1 - mu) ** 2
        pv = np.stack([p11, pd_, p00], -1)
        cnt = rng.multinomial(m // 2, pv)                         # (K, n, 3)
        S = 2 * cnt[..., 0] + cnt[..., 1]                          # successes per (c,e)
        disc = cnt[..., 1]
        N = n * m
        phat = S.sum(1) / N; Z = S / m                              # (K,), (K,n)
        alpha = DELTA * 2.0 ** (-BITS)
        # within-variance UCB (equal sizes): sum of W over pairs = disc/2 ; weight (m/N)/(m/2) = 2/N
        w = 2.0 / N
        V = np.minimum(w * 0.5 * disc.sum(1) + np.sqrt(n * (m // 2) * w ** 2 / 4 * np.log(2 / alpha) / 2), 0.25)
        L_bw = c2.task_bernstein_within(phat, V, N, BITS, DELTA)
        L_kl = kl_inv_lower(phat, (BITS * LN2 + np.log(1 / DELTA)) / N)
        L_naive = kl_inv_lower(phat, np.log(1 / DELTA) / N)
        L_ekl = c2.env_kl(Z, BITS, DELTA); L_eeb = c2.env_eb(Z, BITS, DELTA)
        # bound-maximising selection for each certificate; argmax-phat for naive
        h = np.argmax(phat)
        for name, L, tgt in [("task_kl", L_kl, mu_task), ("task_bw", L_bw, mu_task),
                             ("env_kl", L_ekl, mu_env), ("env_eb", L_eeb, mu_env)]:
            j = np.argmax(L)
            out["cov_" + name].append(tgt[j] >= L[j])
            est = phat[j] if name.startswith("task") else Z[j].mean()
            out["w_" + name].append(est - L[j])
        out["cov_task_naive"].append(mu_task[h] >= L_naive[h])
        j = np.argmax(L_kl); out["cov_env_from_task"].append(mu_env[j] >= L_kl[j])
        out["mu_task_sel"].append(mu_task[h]); out["mu_env_sel"].append(mu_env[h])
        # ANOVA ICC of the selected candidate's outcomes
        y = Z[h]; msb = m * y.var(ddof=1); pbar = y.mean()
        msw = (S[h] - m * y ** 2).sum() / (n * (m - 1))   # sum (Y - ybar_j)^2 = S - m ybar^2 for binary
        out["rho_hat"].append((msb - msw) / (msb + (m - 1) * msw))
    row = {k: float(np.mean(v)) for k, v in out.items()}
    row.update(dict(rho=rho, n=n, m=m, N=n * m, Deff=1 + (m - 1) * rho, R=R))
    return row

rows = []
for rho, n, m in itertools.product([0.0, 0.05, 0.1, 0.2, 0.4], [12, 50, 200], [4, 16, 64]):
    rows.append(one_setting(rho, n, m, R)); print(rows[-1]["rho"], n, m, round(rows[-1]["cov_task_bw"], 3), round(rows[-1]["cov_env_eb"], 3), flush=True)
pd.DataFrame(rows).to_csv("sim_v2_out/simA1_coverage.csv", index=False)
