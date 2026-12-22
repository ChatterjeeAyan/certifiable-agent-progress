"""Independent re-run of the Sim A1 coverage check (45 settings, appendix 'Coverage'), written from the
model description without importing certlib/certlib_v2.  Model (per replication): K=64 candidates,
b=6 bits, delta=0.05, P0=1/2; d_c ~ N(0, 0.02^2); s_e, t_{e,c} Rademacher; a_s=a_i=sqrt(rho P0(1-P0)/2);
mu_{c,e} = clip(P0 + d_c + a_s s_e + a_i t_{e,c}, 0.01, 0.99); m tasks per environment, i.i.d. Bernoulli.
Targets: mu_task(c) = mean_e mu_{c,e} (conditional on the drawn environments); mu_env(c) = P0 + d_c.
Selection: each certificate picks its own argmax (bound-maximising selection); 'naive' = argmax phat with
an uncharged (b=0) Chernoff-kl bound; 'env_from_task' = the task kl certificate read as a bound on mu_env.
Writes mc_simA1_indep.csv."""
import numpy as np, pandas as pd, itertools, sys
sys.path.insert(0, ".")
import indep_bounds as ib

K, B, D, P0 = 64, 6.0, 0.05, 0.5
R = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
g = np.random.Generator(np.random.SFC64(4242))
alpha = D * 2.0 ** -B

def setting(rho, n, m):
    a = np.sqrt(rho * P0 * (1 - P0) / 2)
    cov = {k: 0 for k in ["task_kl", "task_bw", "task_naive", "env_kl", "env_eb", "env_from_task"]}
    for _ in range(R):
        d = g.normal(0, 0.02, K)
        s = np.where(g.random(n) < .5, -1, 1); t = np.where(g.random((K, n)) < .5, -1, 1)
        mu = np.clip(P0 + d[:, None] + a * s[None, :] + a * t, 0.01, 0.99)
        mu_task = mu.mean(1); mu_env = P0 + d
        h = m // 2                                     # pairs per (c,e); m is even here
        n11 = g.binomial(h, mu ** 2)
        q = np.where(1 - mu ** 2 > 0, 2 * mu * (1 - mu) / (1 - mu ** 2), 0)
        ndisc = g.binomial(h - n11, q)
        S = 2 * n11 + ndisc
        N = n * m; phat = S.sum(1) / N; Z = S / m
        # Thm A.1(a): within-variance UCB at alpha/2 (Hoeffding on pair statistics W in [0,1/2]) + Bernstein
        w = (m / N) / h
        V = np.minimum(w * 0.5 * ndisc.sum(1) + np.sqrt(n * h * w ** 2 * 0.25 * np.log(2 / alpha) / 2), 0.25)
        L2 = np.log(2 / alpha)
        L_bw = phat - np.sqrt(2 * V * L2 / N) - 2 * L2 / (3 * N)
        L_kl = ib.kl_lower(phat, (B * np.log(2) + np.log(1 / D)) / N)
        L_nv = ib.kl_lower(phat, np.log(1 / D) / N)
        L_ekl = ib.kl_lower(Z.mean(1), (B * np.log(2) + np.log(1 / D)) / n)
        L_eeb = ib.mp_eb_lower(Z.mean(1), Z.var(1, ddof=1), n, alpha)
        for nm, L, tgt in [("task_kl", L_kl, mu_task), ("task_bw", L_bw, mu_task), ("env_kl", L_ekl, mu_env), ("env_eb", L_eeb, mu_env)]:
            j = int(np.argmax(L)); cov[nm] += tgt[j] >= L[j]
        j = int(np.argmax(phat)); cov["task_naive"] += mu_task[j] >= L_nv[j]
        j = int(np.argmax(L_kl)); cov["env_from_task"] += mu_env[j] >= L_kl[j]
    return {f"cov_{k}": v / R for k, v in cov.items()}

rows = []
for rho, n, m in itertools.product([0.0, 0.05, 0.1, 0.2, 0.4], [12, 50, 200], [4, 16, 64]):
    r = setting(rho, n, m); r.update(rho=rho, n=n, m=m, R=R); rows.append(r)
    print(rho, n, m, {k: round(v, 3) for k, v in r.items() if k.startswith("cov")}, flush=True)
pd.DataFrame(rows).to_csv("mc_simA1_indep.csv", index=False)
