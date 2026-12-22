"""Sim B: sharpness of the repository-level bit limit (Theorem B).
(1) Frontier: largest certifiable bit budget at constant per-environment gain eps, for the product
    certificate (= converse for D-measurable certificates), Chernoff-kl, PAC-Bayes-kl, EB.
(2) Exactness: Monte Carlo false-certification rate of the product test on the extremal two-point
    instance {eps w.p. 1/(1+eps), -1 otherwise} (Delta_env = 0) vs alpha = delta 2^-b.
(3) Coverage of the product LCB on random instances; sign-test counterexample.
Writes sim_v2_out/simB_frontier.csv, simB_exactness.csv, simB_coverage.csv."""
import numpy as np, pandas as pd, os
import certlib_v2 as c2
os.makedirs("sim_v2_out", exist_ok=True)
rng = np.random.default_rng(11)
D = 0.05
# (1)
rows = []
for n in [12, 41, 100]:
    for eps in np.round(np.linspace(0.02, 1.0, 50), 4):
        rows.append(dict(n=n, eps=eps, product=c2.max_bits_product(eps, n, D), kl=c2.max_bits_kl(eps, n, D),
                         pbkl=c2.max_bits_pbkl(eps, n, D), eb=c2.max_bits_eb(eps, n, D)))
pd.DataFrame(rows).to_csv("sim_v2_out/simB_frontier.csv", index=False)
# (2) extremal instance, n small so the probability is measurable
rows = []
M = 2_000_000
for n, eps in [(6, 1.0), (6, 0.5), (8, 0.5), (10, 0.3), (12, 0.25)]:
    bstar = c2.max_bits_product(eps, n, D)
    for b in [bstar - 0.5, bstar - 1e-6, bstar + 0.25]:
        if b < 0: continue
        alpha = D * 2.0 ** (-b)
        X = np.where(rng.random((M, n)) < 1 / (1 + eps), eps, -1.0)
        fc = c2.product_certifies(X, b, D).mean()
        rows.append(dict(n=n, eps=eps, bits=b, bstar=bstar, alpha=alpha, p_all_eps=(1 + eps) ** (-n),
                         false_cert_rate=fc, mc_se=np.sqrt(fc * (1 - fc) / M), M=M))
pd.DataFrame(rows).to_csv("sim_v2_out/simB_exactness.csv", index=False)
# (3) coverage of the product LCB on random instances (Beta-distributed D on [-1,1]); and sign-test counterexample
rows = []
for n in [12, 41]:
    for b in [0, 4, 8]:
        for (aa, bb) in [(2, 2), (5, 1), (0.5, 0.5), (1, 3)]:
            X = 2 * rng.beta(aa, bb, (200_000, n)) - 1
            mu = 2 * aa / (aa + bb) - 1
            L = c2.product_lcb(X, b, D)
            rows.append(dict(n=n, bits=b, beta_a=aa, beta_b=bb, delta_env=mu, miscoverage=np.mean(L > mu),
                             alpha=D * 2.0 ** (-b)))
# sign test counterexample: D in {eps, -1}, P(D=eps)=1/(1+eps): Delta=0, theta=P(D>0)>1/2; all-positive prob
for n, eps in [(12, 0.1), (12, 0.02)]:
    rows.append(dict(n=n, bits=np.nan, beta_a=np.nan, beta_b=np.nan, delta_env=0.0,
                     miscoverage=(1 + eps) ** (-n), alpha=np.nan, note=f"sign test: P(all {n} D_j>0) with eps={eps}"))
pd.DataFrame(rows).to_csv("sim_v2_out/simB_coverage.csv", index=False)
print(pd.read_csv("sim_v2_out/simB_exactness.csv").round(5).to_string())
print(pd.read_csv("sim_v2_out/simB_coverage.csv").round(5).to_string())
f = pd.read_csv("sim_v2_out/simB_frontier.csv"); print(f[f.eps.isin([0.1, 0.24, 0.5, 1.0])].round(2).to_string())
