"""Sim C: certification-aware search under a hierarchical prior (Theorem C.1, Corollary C.1) and
split-vs-full guarantee comparison (Proposition C.3). Model T (iid tasks), Bernoulli outcomes.
Synthetic landscapes; free-text description lengths drawn from U(95,406) bits (the range measured in
the ALFWorld case study), knob settings' LM description lengths from U(20,40) bits.
Writes sim_v2_out/simC_hier.csv, simC_split.csv."""
import numpy as np, pandas as pd, os
from certlib import kl_inv_lower, LN2
import certlib_v2 as c2
os.makedirs("sim_v2_out", exist_ok=True)
DELTA, DELTA2 = 0.05, 0.05
rng = np.random.default_rng(3)

def landscape(kind, seed):
    g = np.random.default_rng(seed)
    K, F, mu0 = 64, 200, 0.30
    mu_k = np.clip(mu0 + g.normal(0.02, 0.03, K), 0.01, 0.99)
    mu_f = np.clip(mu0 + g.normal(0.04, 0.06, F), 0.01, 0.99)
    b_f = g.uniform(95, 406, F)
    if kind == "strong_freetext":
        mu_f[0] = mu0 + 0.25; b_f[0] = 95.0
    b_lm_k = g.uniform(20, 40, K)
    mu = np.concatenate([mu_k, mu_f]); is_knob = np.r_[np.ones(K, bool), np.zeros(F, bool)]
    b_lm = np.concatenate([b_lm_k, b_f])
    return mu, is_knob, b_lm, K

def kl_lcb(phat, bits, N):
    return kl_inv_lower(phat, (bits * LN2 + np.log(1 / DELTA)) / N)

rows = []
R = 2000
for kind in ["default", "strong_freetext"]:
    mu, is_knob, b_lm, K = landscape(kind, 1)
    b_h = c2.hier_bits(is_knob, b_lm, K, 0.5)
    b_k = np.where(is_knob, np.log2(K), np.inf)
    for N in [324, 1000, 3000, 10000]:
        S = rng.binomial(N, mu[None, :], size=(R, len(mu)))
        ph = S / N
        res = {}
        for name, bits, sel in [("EMP_hier", b_h, "emp"), ("BM_hier", b_h, "bm"), ("BM_knob", b_k, "bm"),
                                ("BM_lm", b_lm, "bm")]:
            fin = np.isfinite(bits)
            L = np.full_like(ph, -np.inf); L[:, fin] = kl_lcb(ph[:, fin], bits[fin], N)
            if sel == "emp":
                j = np.argmax(np.where(fin, ph, -np.inf), 1)
            else:
                j = np.argmax(L, 1)
            Lj = L[np.arange(R), j]; muj = mu[j]
            rows.append(dict(landscape=kind, N=N, rule=name, mean_cert=Lj.mean(), mean_true=muj.mean(),
                             coverage=np.mean(muj >= Lj), frac_freetext=np.mean(~is_knob[j]),
                             mean_bits_sel=bits[j].mean()))
            if name == "BM_hier":
                pen_fixed = c2.pen_kl(mu, b_h, N, DELTA, DELTA2, uniform=False)
                pen_unif = c2.pen_kl(mu, b_h, N, DELTA, DELTA2, uniform=True)
                rhs_knob = np.max((mu - pen_fixed)[is_knob]); rhs_all = np.max(mu - pen_unif)
                rows[-1].update(oracle_rhs_fixed_knob=rhs_knob, oracle_rhs_uniform=rhs_all,
                                oracle_holds_fixed=np.mean(muj >= rhs_knob), oracle_holds_uniform=np.mean(muj >= rhs_all),
                                cert_ge_rhs_fixed=np.mean(Lj >= rhs_knob), best_true=mu.max(), base=0.30)
pd.DataFrame(rows).to_csv("sim_v2_out/simC_hier.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string())

# ---- split vs full (Proposition C.3) ----
def guarantee_full(b, N, d=DELTA):
    return (np.sqrt(b * LN2 + np.log(1 / d)) + np.sqrt(np.log(1 / d))) / np.sqrt(2 * N)
def guarantee_split(b, N, rho, d=DELTA):
    A1 = np.sqrt(b * LN2 + np.log(1 / d)) + np.sqrt(np.log(1 / d)); A2 = 2 * np.sqrt(np.log(1 / d))
    return A1 / np.sqrt(2 * (1 - rho) * N) + A2 / np.sqrt(2 * rho * N)
def rho_star(b, d=DELTA):
    A1 = np.sqrt(b * LN2 + np.log(1 / d)) + np.sqrt(np.log(1 / d)); A2 = 2 * np.sqrt(np.log(1 / d))
    return A2 ** (2 / 3) / (A1 ** (2 / 3) + A2 ** (2 / 3))

rows = []
k = 8; Kc = 2 ** k; N = 1000; R = 3000
g = np.random.default_rng(5)
for land in ["dense", "needle"]:
    mu = 0.5 + (g.normal(0, 0.03, Kc) if land == "dense" else np.r_[0.08, np.zeros(Kc - 1)])
    for extra in [0, 40]:          # prior charges k (matched) or k+40 bits (mismatched, e.g. raw LLM text prior)
        b = k + extra
        Yfull = None
        for rho in [None] + list(np.round(np.arange(0.1, 0.95, 0.05), 2)):
            if rho is None:
                S = g.binomial(N, mu[None, :], size=(R, Kc)); ph = S / N
                L = kl_lcb(ph, b, N); j = np.argmax(L, 1); Lj = L[np.arange(R), j]
                rows.append(dict(landscape=land, prior_bits=b, rule="full_BM", rho=np.nan, mean_cert=Lj.mean(),
                                 mean_true=mu[j].mean(), coverage=np.mean(mu[j] >= Lj),
                                 guarantee=mu.max() - guarantee_full(b, N), rho_star=rho_star(b)))
                bmix = -np.log2(0.5 / Kc + 0.5 * 2.0 ** (-b))   # mixture with the code of the search itself
                L = kl_lcb(ph, bmix, N); j = np.argmax(L, 1); Lj = L[np.arange(R), j]
                rows.append(dict(landscape=land, prior_bits=b, rule="full_BM_mixture", rho=np.nan, mean_cert=Lj.mean(),
                                 mean_true=mu[j].mean(), coverage=np.mean(mu[j] >= Lj),
                                 guarantee=mu.max() - guarantee_full(bmix, N), rho_star=rho_star(b)))
            else:
                N2 = int(round(rho * N)); N1 = N - N2
                S1 = g.binomial(N1, mu[None, :], size=(R, Kc)); j = np.argmax(S1, 1)
                S2 = g.binomial(N2, mu[j]); Lj = kl_lcb(S2 / N2, 0.0, N2)
                rows.append(dict(landscape=land, prior_bits=b, rule="split", rho=rho, mean_cert=Lj.mean(),
                                 mean_true=mu[j].mean(), coverage=np.mean(mu[j] >= Lj),
                                 guarantee=mu.max() - guarantee_split(b, N, rho), rho_star=rho_star(b)))
df = pd.DataFrame(rows); df.to_csv("sim_v2_out/simC_split.csv", index=False)
summ = []
for (land, b), d in df.groupby(["landscape", "prior_bits"]):
    f = d[d.rule == "full_BM"].iloc[0]; fm = d[d.rule == "full_BM_mixture"].iloc[0]; s = d[d.rule == "split"]
    sb = s.loc[s.mean_cert.idxmax()]; sg = s.loc[s.guarantee.idxmax()]
    summ.append(dict(landscape=land, prior_bits=b, full_cert=f.mean_cert, full_mixture_cert=fm.mean_cert, full_mixture_guarantee=fm.guarantee, best_split_cert=sb.mean_cert,
                     best_split_rho_sim=sb.rho, full_guarantee=f.guarantee, best_split_guarantee=sg.guarantee,
                     rho_guarantee_grid=sg.rho, rho_star_formula=f.rho_star, min_cov=d.coverage.min()))
pd.DataFrame(summ).to_csv("sim_v2_out/simC_split_summary.csv", index=False)
print(pd.DataFrame(summ).round(4).to_string())
