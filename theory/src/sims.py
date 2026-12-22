"""sims.py -- Monte Carlo verification of the theory section.

Sim 1 (coverage): clustered agent benchmark, K = 2^k candidate scaffolds, adaptive argmax selection;
        coverage of task-level / environment-level / paired / PAC-Bayes-Gibbs certificates.
Sim 2 (lower bound): needle-in-haystack instances; power of the Occam certifier vs. the
        Neyman-Pearson-optimal level-delta test (upper bound on ANY valid certifier) vs. chi^2 bound.
Sim 3 (split): full-sample Occam vs. rho-holdout select-then-certify, with selection.

Usage: python sims.py [quick]
Outputs CSVs in ./sim_out/.
"""
import os, sys, time
import numpy as np
from scipy import stats
from scipy.special import expit, logsumexp
import certlib as cl

OUT = "sim_out"
DELTA = 0.05
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)   # probabilists' Hermite: E f(Z), Z~N(0,1)
GH_W = GH_W / GH_W.sum()


def gauss_mean_sigmoid(loc, sd):
    """E[sigmoid(loc + sd*Z)], Z~N(0,1); loc any shape."""
    loc = np.asarray(loc, float)
    return (expit(loc[..., None] + sd * GH_X) * GH_W).sum(-1)


# ----------------------------------------------------------------------------------------------
# Sim 1: coverage under adaptive selection with clustered data
# ----------------------------------------------------------------------------------------------
def sim1_setting(args):
    n_clusters, sig_u, reps, seed, k = args
    rng = np.random.default_rng(seed)
    K = 2 ** k
    N_target, sig_v, sig_t = 500, 0.3, 1.0
    a = np.log(0.6 / 0.4) + 0.10 * rng.standard_normal(K)            # candidate main effects (fixed)
    mu_env = gauss_mean_sigmoid(a, np.sqrt(sig_u**2 + sig_v**2 + sig_t**2))   # exact E_e mu_e(h)
    lam = N_target / n_clusters
    top_m = 16                                                        # Gibbs posterior: uniform on top-16
    bits = float(k)
    rec = []
    for r in range(reps):
        u = sig_u * rng.standard_normal(n_clusters)
        # iid cluster sizes, correlated with difficulty (bigger repos harder when sig_u>0)
        s = 0.8 * rng.standard_normal(n_clusters) - (0.5 * u / sig_u if sig_u > 0 else 0.0)
        m = 1 + rng.poisson((lam - 1) * np.exp(s - 0.32 - (0.125 if sig_u > 0 else 0.0)))
        N = int(m.sum())
        cid = np.repeat(np.arange(n_clusters), m)
        v = sig_v * rng.standard_normal((n_clusters, K))
        t = sig_t * rng.standard_normal(N)
        logits = a[None, :] + u[cid][:, None] + v[cid] + t[:, None]      # N x K
        Y = (rng.random((N, K)) < expit(logits)).astype(np.float32)
        # truths
        mu_e = gauss_mean_sigmoid(a[None, :] + u[:, None] + v, sig_t)   # n x K   (mu_e(h) for seen envs)
        mu_task = (m[:, None] * mu_e).sum(0) / N                          # composition-weighted
        # statistics
        phat = Y.mean(0)
        Zc = np.zeros((n_clusters, K)); np.add.at(Zc, cid, Y); Zc /= m[:, None]
        zbar = Zc.mean(0); zvar = Zc.var(0, ddof=1)
        h = int(np.argmax(phat)); B = 0
        Dt = Y[:, h] - Y[:, B]; Dc = Zc[:, h] - Zc[:, B]
        top = np.argsort(-phat)[:top_m]
        bits_Q = np.log2(K / top_m)
        row = dict(n=n_clusters, sig_u=sig_u, N=N, h=h,
                   mu_task=mu_task[h], mu_env=mu_env[h], phat=phat[h], zbar=zbar[h],
                   d_task=mu_task[h] - mu_task[B], d_env=mu_env[h] - mu_env[B],
                   gibbs_task=mu_task[top].mean(), gibbs_env=mu_env[top].mean(),
                   T0=float(cl.lcb(phat[h], N, 0, DELTA, "chernoff")),
                   T_ch=float(cl.lcb(phat[h], N, bits, DELTA, "chernoff")),
                   T_pb=float(cl.lcb(phat[h], N, bits, DELTA, "pbkl")),
                   T_ex=float(cl.lcb(phat[h], N, bits, DELTA, "exact", successes=Y[:, h].sum())),
                   E0=float(cl.lcb(zbar[h], n_clusters, 0, DELTA, "chernoff")),
                   E_ch=float(cl.lcb(zbar[h], n_clusters, bits, DELTA, "chernoff")),
                   E_pb=float(cl.lcb(zbar[h], n_clusters, bits, DELTA, "pbkl")),
                   E_eb=float(cl.eb_lcb(zbar[h], zvar[h], n_clusters, bits, DELTA)),
                   PT_kl=float(cl.paired_lcb_kl(Dt.mean(), N, bits, DELTA)),
                   PT_eb=float(cl.paired_lcb_eb(Dt.mean(), Dt.var(ddof=1), N, bits, DELTA)),
                   PE_kl=float(cl.paired_lcb_kl(Dc.mean(), n_clusters, bits, DELTA)),
                   PE_eb=float(cl.paired_lcb_eb(Dc.mean(), Dc.var(ddof=1), n_clusters, bits, DELTA)),
                   G_task=float(cl.lcb(phat[top].mean(), N, bits_Q, DELTA, "pbkl")),
                   G_env=float(cl.lcb(zbar[top].mean(), n_clusters, bits_Q, DELTA, "pbkl")))
        rec.append(row)
    return rec


# ----------------------------------------------------------------------------------------------
# Sim 2: lower-bound tightness on needle instances
# ----------------------------------------------------------------------------------------------
def sim2_setting(args):
    k, N, p, eps_grid, reps, seed = args
    rng = np.random.default_rng(seed)
    K = 2 ** k
    out = []
    # NP statistic for P0 vs uniform mixture of P_j (needle at j with p+eps) depends on counts S_j
    for eps in eps_grid:
        q = p + eps
        l1, l0 = np.log(q / p), np.log((1 - q) / (1 - p))
        def stat(S):
            return logsumexp(S * l1 + (N - S) * l0, axis=1)
        S0 = rng.binomial(N, p, size=(reps, K)).astype(float)
        S1 = rng.binomial(N, p, size=(reps, K)).astype(float)
        S1[:, 0] = rng.binomial(N, q, size=reps)
        T0, T1 = stat(S0), stat(S1)
        thr = np.quantile(T0, 1 - DELTA)
        np_power = float((T1 > thr).mean())
        np_size = float((T0 > thr).mean())
        # Occam certifier with uniform prior (b = k bits), select argmax
        smax1 = S1.max(1); sel1 = S1.argmax(1)
        L_ch = cl.lcb(smax1 / N, N, k, DELTA, "chernoff")
        L_ex = cl.lcb(smax1 / N, N, k, DELTA, "exact", successes=smax1)
        smax0 = S0.max(1)
        L0_ch = cl.lcb(smax0 / N, N, k, DELTA, "chernoff")
        chi2 = ((1 + eps**2 / (p * (1 - p))) ** N - 1) / K
        out.append(dict(k=k, N=N, p=p, eps=eps,
                        np_power=np_power, np_size=np_size,
                        occam_ch_power=float((L_ch > p).mean()),
                        occam_ex_power=float((L_ex > p).mean()),
                        occam_ch_correct=float(((L_ch > p) & (sel1 == 0)).mean()),
                        occam_null_false=float((L0_ch > p).mean()),
                        chi2_power_ub=float(min(1.0, DELTA + 0.5 * np.sqrt(chi2)))))
    return out


# ----------------------------------------------------------------------------------------------
# Sim 3: full-sample Occam vs rho-holdout (select on (1-rho)N, certify on rho N)
# ----------------------------------------------------------------------------------------------
def sim3_setting(args):
    landscape, k, N, rhos, reps, seed = args
    rng = np.random.default_rng(seed)
    K = 2 ** k
    if landscape == "null":
        mu = np.full(K, 0.6)
    elif landscape == "needle":
        mu = np.full(K, 0.6); mu[0] = 0.68
    elif landscape == "dense":
        mu = np.clip(0.6 + 0.02 * rng.standard_normal(K), 0, 1)
    rows = []
    # sample per-candidate success counts on disjoint chunks: selection part and certification part
    for rho in rhos:
        n_c = int(round(rho * N)); n_s = N - n_c
        Ss = rng.binomial(n_s, mu, size=(reps, K)).astype(float)
        Sc = rng.binomial(n_c, mu, size=(reps, K)).astype(float)
        St = Ss + Sc
        # holdout: select on Ss, certify on Sc (0 bits)
        hs = Ss.argmax(1); sc = Sc[np.arange(reps), hs]
        Lh_ex = cl.lcb(sc / n_c, n_c, 0, DELTA, "exact", successes=sc)
        Lh_ch = cl.lcb(sc / n_c, n_c, 0, DELTA, "chernoff")
        Lh_ex2 = cl.lcb(sc / n_c, n_c, 0, DELTA / 2, "exact", successes=sc)
        # full-sample Occam on all N (b = k bits, uniform prior)
        hf = St.argmax(1); sf = St[np.arange(reps), hf]
        Lf_ex = cl.lcb(sf / N, N, k, DELTA, "exact", successes=sf)
        Lf_ch = cl.lcb(sf / N, N, k, DELTA, "chernoff")
        Lf_ex2 = cl.lcb(sf / N, N, k, DELTA / 2, "exact", successes=sf)
        both = np.maximum(Lh_ex2, Lf_ex2)
        rows.append(dict(landscape=landscape, k=k, N=N, rho=rho,
                         EL_hold_ex=Lh_ex.mean(), EL_hold_ch=Lh_ch.mean(),
                         EL_full_ex=Lf_ex.mean(), EL_full_ch=Lf_ch.mean(), EL_both_ex=both.mean(),
                         Emu_hold=mu[hs].mean(), Emu_full=mu[hf].mean(),
                         cov_hold=(Lh_ex <= mu[hs]).mean(), cov_full=(Lf_ex <= mu[hf]).mean(),
                         cov_both=(both <= np.where(Lf_ex2 >= Lh_ex2, mu[hf], mu[hs])).mean()))
    return rows


# ----------------------------------------------------------------------------------------------
# Sim 3b: correlated candidates, prior charges b bits regardless of the search size.
#   Each candidate's outcome on task i equals a shared outcome C_i ~ Bern(mu0) except on a random
#   eta-fraction of tasks where it is an independent Bern(mu0) draw. eta=1: independent candidates;
#   eta=0: identical candidates. Selection optimism ~ sqrt(eta * v * 2 ln K / N).
# ----------------------------------------------------------------------------------------------
def _corr_counts(rng, n, K, eta, mu0, reps):
    SC = rng.binomial(n, mu0, size=reps)[:, None]                   # shared successes
    A = rng.binomial(np.broadcast_to(SC, (reps, K)), 1 - eta)        # kept shared successes
    R = (SC - A) + rng.binomial(np.broadcast_to(n - SC, (reps, K)), eta)   # replaced tasks
    return (A + rng.binomial(R, mu0)).astype(float)


def sim3b_setting(args):
    eta, K, N, rho, bits_grid, reps, seed = args
    rng = np.random.default_rng(seed)
    mu0 = 0.6
    n_c = int(round(rho * N)); n_s = N - n_c
    Ss = _corr_counts(rng, n_s, K, eta, mu0, reps)
    Sc = _corr_counts(rng, n_c, K, eta, mu0, reps)
    # NB: shared component drawn independently for the two chunks (tasks are disjoint).
    St = Ss + Sc
    hs = Ss.argmax(1); sc = Sc[np.arange(reps), hs]
    Lh = cl.lcb(sc / n_c, n_c, 0, DELTA, "exact", successes=sc)
    sf = St.max(1)
    rows = []
    for b in bits_grid:
        Lf = cl.lcb(sf / N, N, b, DELTA, "exact", successes=sf)
        Lf_ch = cl.lcb(sf / N, N, b, DELTA, "chernoff")
        Lf_pb = cl.lcb(sf / N, N, b, DELTA, "pbkl")
        rows.append(dict(eta=eta, K=K, N=N, rho=rho, bits=b,
                         EL_full_ex=Lf.mean(), EL_full_ch=Lf_ch.mean(), EL_full_pb=Lf_pb.mean(),
                         EL_hold_ex=Lh.mean(),
                         EL_hold_ch=cl.lcb(sc / n_c, n_c, 0, DELTA, "chernoff").mean(),
                         EL_hold_pb=cl.lcb(sc / n_c, n_c, 0, DELTA, "pbkl").mean(),
                         cov_full=(Lf <= mu0).mean(), Ephat_full=(sf / N).mean()))
    return rows


def main(quick=False):
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    R1 = 300 if quick else 2000
    jobs1 = [(n, su, R1, 1000 + 17 * i + j, 8) for i, n in enumerate([12, 50, 200])
             for j, su in enumerate([0.0, 0.5, 1.0, 1.5])]
    R2 = 1000 if quick else 4000
    jobs2 = []
    for i, (k, N) in enumerate([(4, 500), (8, 500), (12, 500), (8, 2000)]):
        sc = np.sqrt(k * np.log(2) / N)
        jobs2.append((k, N, 0.5, list(np.round(sc * np.linspace(0.1, 2.0, 20), 5)), R2, 2000 + i))
    for i, (k, N) in enumerate([(4, 500), (8, 500), (12, 500)]):   # low-error regime p = k/N
        jobs2.append((k, N, k / N, list(np.round((k / N) * np.linspace(0.1, 4.0, 20), 6)), R2, 2100 + i))
    R3 = 1000 if quick else 4000
    rhos = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    jobs3 = [(ls, k, 500, rhos, R3, 3000 + 31 * i + k) for i, ls in enumerate(["null", "needle", "dense"])
             for k in range(0, 13)]
    R3b = 1000 if quick else 4000
    bgrid = list(np.arange(0, 41, 1.0))
    jobs3b = [(eta, 256, N, 0.5, bgrid, R3b, 4000 + 7 * i + N) for i, eta in enumerate([0.0, 0.05, 0.2, 0.5, 1.0])
              for N in [500, 2000]]
    try:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(16)
        f1 = pool.map(sim1_setting, jobs1); f2 = pool.map(sim2_setting, jobs2); f3 = pool.map(sim3_setting, jobs3); f3b = pool.map(sim3b_setting, jobs3b)
        pool.close()
    except (PermissionError, OSError):          # sandboxed environments without semaphores
        f1 = list(map(sim1_setting, jobs1)); f2 = list(map(sim2_setting, jobs2)); f3 = list(map(sim3_setting, jobs3)); f3b = list(map(sim3b_setting, jobs3b))
    df1 = pd.DataFrame([r for rr in f1 for r in rr]); df1.to_csv(f"{OUT}/sim1_coverage_raw.csv", index=False)
    pd.DataFrame([r for rr in f2 for r in rr]).to_csv(f"{OUT}/sim2_lowerbound.csv", index=False)
    pd.DataFrame([r for rr in f3 for r in rr]).to_csv(f"{OUT}/sim3_split.csv", index=False)
    pd.DataFrame([r for rr in f3b for r in rr]).to_csv(f"{OUT}/sim3b_split_correlated.csv", index=False)
    print(f"done in {time.time() - t0:.1f}s; sim1 rows={len(df1)}")


if __name__ == "__main__":
    main(quick=(len(sys.argv) > 1 and sys.argv[1] == "quick"))
