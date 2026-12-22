"""Retrospective certification of public SWE-bench leaderboard results.

Inputs : subs_raw.csv, outcomes_raw.parquet (from build_swebench_data.py)
Outputs: swebench_tidy.parquet (checkpoint), swebench_submissions.csv,
         cert_submissions.csv, cert_sota_jumps.csv, cert_pairs_same_model.csv,
         cert_pairs_mini_models.csv, repo_heterogeneity.csv, cert_fraction_by_bits.csv
"""
import os, re, sys, json
import numpy as np, pandas as pd
sys.path.append(os.getcwd())
import certbounds as cb

DELTA = 0.05
BITS = [0, 8, 16, 32, 64]
NTASK = {"verified": 500, "lite": 300, "multilingual": 300}
MAX_REPORT_GAP_PP = 1.0     # exclude per-instance files inconsistent with metadata by > 1pp
N_PERM_ENV = 200
N_PERM_TASK = 20

ALIASES = {
    "claude-opus-4-5": "claude-opus-4-5-20251101", "claude-sonnet-3-7": "claude-sonnet-3-7-20250219",
    "claude-sonnet-4-5": "claude-sonnet-4-5-20250929", "claude-sonnet-4": "claude-sonnet-4-20250514",
    "gpt-5-2": "gpt-5-2-2025-12-11", "gpt-5": "gpt-5-2025-08-07", "gpt-4-1": "gpt-4-1-20250414",
    "gemini-2-0-flash-(v20241212-experimental)": "gemini-2-0-flash-exp",
    "codeact-v2-1-(claude-3-5-sonnet-20241022)": "claude-sonnet-3-5-20241022",
    "o4-mini": "o4-mini-20250416", "o3": "o3-20250416",
    "gpt-4-1-2025-04-14": "gpt-4-1-20250414", "gpt-4-1-mini-2025-04-14": "gpt-4-1-mini-20250414",
    "gpt-4o-2024-11-20": "gpt-4o-20241120", "claude-sonnet-3-7-sonnet-20250219": "claude-sonnet-3-7-20250219",
}


def norm_one(s):
    s = s.strip().lower()
    s = re.sub(r"^https?://huggingface\.co/", "", s); s = s.split("/")[-1]
    s = s.replace(".", "-").replace("_", "-").replace(" ", "-")
    s = re.sub(r"^claude-(\d)-(\d)-(sonnet|opus|haiku)", r"claude-\3-\1-\2", s)
    s = re.sub(r"^claude-(\d)-(sonnet|opus|haiku)", r"claude-\2-\1", s)
    return ALIASES.get(s, s)


def model_key(model, display):
    m = model if isinstance(model, str) and model.strip() else (
        display if isinstance(display, str) and display.strip().lower() != "undisclosed" else None)
    if m is None:
        return None
    return "+".join(sorted(set(norm_one(p) for p in re.split(r"[;,]", m) if p.strip())))


def repo_of(iid):
    org, rest = iid.split("__", 1)
    return org + "/" + rest.rsplit("-", 1)[0]


# ------------------------------------------------------------------ tidy data
def build_tidy():
    S = pd.read_csv("subs_raw.csv", parse_dates=["date"])
    O = pd.read_parquet("outcomes_raw.parquet")
    O = O[O.instance_id.str.match(r"^[^_]+__.+-\d+$")]         # drop malformed ids (1 in multilingual)
    rows = []
    for sp, n in NTASK.items():
        uni = np.sort(O.loc[O.split == sp, "instance_id"].unique())
        assert len(uni) == n, (sp, len(uni))
        o = O[O.split == sp]
        subs = S.loc[(S.split == sp) & S.source.notna(), "submission"]
        grid = pd.MultiIndex.from_product([subs, uni], names=["submission", "instance_id"]).to_frame(index=False)
        g = grid.merge(o.drop(columns="split"), on=["submission", "instance_id"], how="left")
        g["listed"] = g.resolved.notna()
        g["resolved"] = g.resolved.fillna(False).astype(bool)
        g["split"] = sp
        rows.append(g)
    T = pd.concat(rows, ignore_index=True)
    T["repo"] = T.instance_id.map(repo_of)
    # submission table
    agg = T.groupby(["split", "submission"]).agg(n_resolved=("resolved", "sum"), n_listed=("listed", "sum")).reset_index()
    S = S.drop(columns=["n_listed"]).merge(agg, on=["split", "submission"], how="left")
    S["n_tasks"] = S.split.map(NTASK)
    S["rate"] = S.n_resolved / S.n_tasks
    S["reported_resolved"] = pd.to_numeric(S.reported_resolved, errors="coerce")
    S["gap_pp"] = 100 * S.rate - S.reported_resolved
    S["model_key"] = [model_key(a, b) for a, b in zip(S.model, S.model_display)]
    S["single_model"] = S.model_key.notna() & ~S.model_key.fillna("").str.contains(r"\+")
    S["is_mini"] = S.agent.fillna("").str.lower().eq("mini-swe-agent")
    status = np.where(S.source.isna(), "no_per_instance_data",
                      np.where(S.gap_pp.abs() > MAX_REPORT_GAP_PP, "inconsistent_with_metadata", "ok"))
    S["status"] = status
    T = T.merge(S[["split", "submission", "status"]], on=["split", "submission"])
    T = T[T.status == "ok"].drop(columns="status")
    return S, T


# ------------------------------------------------------------------ per-submission certificates
def repo_means(T_sub):
    return T_sub.groupby("repo").resolved.mean()


def cert_submission(y, m_repo, N):
    k = int(y.sum()); out = dict(rate=k / N)
    out["lb_cp"] = float(cb.cp_lower(k, N, DELTA))
    for b in BITS:
        out[f"lb_kl_b{b}"] = float(cb.kl_inv_lower(k / N, cb.maurer_c(N, DELTA, b))[0])
        out[f"lb_cp_b{b}"] = float(cb.cp_lower(k, N, DELTA * 2.0 ** -b))
    m = m_repo.values; n = len(m)
    out["n_repos"] = n; out["env_mean"] = float(m.mean())
    for b in BITS:
        out[f"env_lb_kl_b{b}"] = cb.kl_lower_bounded(m, DELTA, b)
        out[f"env_lb_eb_b{b}"] = cb.eb_lower(m, DELTA, b)
        out[f"env_lb_bet_b{b}"] = cb.betting_lower(m, DELTA, b, n_perm=N_PERM_ENV, grid=1001)
    # design effect for the task-weighted mean under repository clustering (CR0 sandwich)
    p = k / N
    # cluster totals of residuals
    out["se_iid"] = float(np.sqrt(p * (1 - p) / N))
    return out


def design_effect(T_sub):
    y = T_sub.resolved.values.astype(float); p = y.mean(); N = len(y)
    r = T_sub.assign(e=y - p).groupby("repo").e.sum().values
    G = len(r)
    v_cr = (G / (G - 1)) * (r ** 2).sum() / N ** 2
    v_iid = p * (1 - p) / N
    return float(np.sqrt(v_cr)), float(v_cr / v_iid) if v_iid > 0 else np.nan


# ------------------------------------------------------------------ paired comparisons
def compare(TA, TB, bits_list, with_task_bet=False):
    """TA, TB: per-instance frames (same split) sorted by instance_id."""
    ya = TA.resolved.values.astype(int); yb = TB.resolved.values.astype(int)
    mA = repo_means(TA); mB = repo_means(TB).reindex(mA.index)
    rows = []
    for b in bits_list:
        r = cb.paired_task_bounds(ya, yb, DELTA, b)
        if with_task_bet:
            z = (ya - yb + 1) / 2
            r["lb_bet"] = 2 * cb.betting_lower(z, DELTA, b, n_perm=N_PERM_TASK, grid=2001) - 1
        e = cb.paired_env_bounds(mA.values, mB.values, DELTA, b, n_perm=N_PERM_ENV)
        r.update({f"env_{k}": v for k, v in e.items()})
        r["bits"] = b
        rows.append(r)
    return rows


def main():
    S, T = build_tidy()
    T.to_parquet("swebench_tidy.parquet", index=False)
    S.to_csv("swebench_submissions.csv", index=False)
    T = T.sort_values(["split", "submission", "instance_id"])
    by = {k: g for k, g in T.groupby(["split", "submission"])}
    ok = S[S.status == "ok"].sort_values(["split", "date", "submission"]).reset_index(drop=True)

    # ---- per-submission certificates
    cert = []
    for _, s in ok.iterrows():
        g = by[(s.split, s.submission)]
        c = cert_submission(g.resolved.values, repo_means(g), s.n_tasks)
        c["se_cr"], c["deff"] = design_effect(g)
        cert.append(dict(split=s.split, submission=s.submission, date=s.date, name=s["name"],
                         model_key=s.model_key, agent=s.agent, is_mini=s.is_mini, attempts=s.attempts, **c))
    C = pd.DataFrame(cert); C.to_csv("cert_submissions.csv", index=False)
    print("per-submission certificates:", C.groupby("split").size().to_dict(), flush=True)

    # ---- SOTA progression (by submission date; strict improvement over running max)
    jumps = []
    for (sp, board), sub in [((sp, "all"), ok[ok.split == sp]) for sp in NTASK] + \
                            [(("verified", "mini-SWE-agent"), ok[(ok.split == "verified") & ok.is_mini])]:
        best = None
        for _, s in sub.iterrows():
            if best is None:
                best = s; continue
            if s.n_resolved > best.n_resolved:
                rows = compare(by[(sp, s.submission)], by[(sp, best.submission)], BITS, with_task_bet=True)
                for r in rows:
                    jumps.append(dict(split=sp, board=board, new=s.submission, new_name=s["name"], new_date=s.date,
                                      prev=best.submission, prev_name=best["name"], prev_date=best.date,
                                      new_rate=s.rate, prev_rate=best.rate, **r))
                best = s
    J = pd.DataFrame(jumps); J.to_csv("cert_sota_jumps.csv", index=False)
    print("SOTA jumps:", J[J.bits == 0].groupby(["split", "board"]).size().to_dict(), flush=True)

    # ---- same model, different scaffold (all pairs within model group, higher - lower)
    pairs = []
    for sp in NTASK:
        sub = ok[(ok.split == sp) & ok.single_model]
        for mk, g in sub.groupby("model_key"):
            if len(g) < 2:
                continue
            g = g.sort_values("n_resolved", ascending=False).reset_index(drop=True)
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    A, B = g.loc[i], g.loc[j]
                    same_agent = (A.agent == B.agent)
                    for r in compare(by[(sp, A.submission)], by[(sp, B.submission)], BITS):
                        pairs.append(dict(split=sp, model_key=mk, A=A.submission, B=B.submission,
                                          A_agent=A.agent, B_agent=B.agent, same_agent_family=same_agent,
                                          A_rate=A.rate, B_rate=B.rate, **r))
    P = pd.DataFrame(pairs); P.to_csv("cert_pairs_same_model.csv", index=False)
    print("same-model pairs:", P[P.bits == 0].groupby("split").size().to_dict(), flush=True)

    # ---- fixed scaffold (mini-SWE-agent, verified), models adjacent in rank
    mm = ok[(ok.split == "verified") & ok.is_mini].sort_values("n_resolved", ascending=False).reset_index(drop=True)
    mp = []
    for i in range(len(mm) - 1):
        A, B = mm.loc[i], mm.loc[i + 1]
        for r in compare(by[("verified", A.submission)], by[("verified", B.submission)], BITS):
            mp.append(dict(rank=i + 1, A=A.submission, B=B.submission, A_rate=A.rate, B_rate=B.rate, **r))
    MP = pd.DataFrame(mp); MP.to_csv("cert_pairs_mini_adjacent.csv", index=False)

    # ---- repository heterogeneity
    het = []
    for sp in NTASK:
        u = T[T.split == sp].drop_duplicates("instance_id")
        share = u.repo.value_counts()
        rr = T[T.split == sp].groupby(["submission", "repo"]).resolved.mean().unstack()
        for repo, n in share.items():
            het.append(dict(split=sp, repo=repo, n_tasks=int(n), share=n / len(u),
                            mean_success_across_subs=float(rr[repo].mean()),
                            sd_success_across_subs=float(rr[repo].std())))
    H = pd.DataFrame(het); H.to_csv("repo_heterogeneity.csv", index=False)

    # ---- fraction certifiable by bits
    def frac(df, col):
        return df.groupby("bits")[col].apply(lambda x: float((x > 0).mean()))
    F = []
    for (sp, board), g in J.groupby(["split", "board"]):
        g24 = g[g.new_date >= "2024-01-01"]
        for col in ["lb_cp_disc", "lb_kl", "lb_eb", "lb_bet", "env_lb_kl", "env_lb_eb", "env_lb_bet"]:
            for b, f in frac(g24, col).items():
                F.append(dict(set="sota_jumps_since2024", split=sp, board=board, method=col, bits=b, frac=f,
                              n=int((g24.bits == b).sum())))
    for sp, g in P.groupby("split"):
        for col in ["lb_cp_disc", "lb_kl", "lb_eb", "env_lb_kl", "env_lb_eb", "env_lb_bet"]:
            for b, f in frac(g, col).items():
                F.append(dict(set="same_model_pairs", split=sp, board="all", method=col, bits=b, frac=f,
                              n=int((g.bits == b).sum())))
    for col in ["lb_cp_disc", "lb_kl", "lb_eb", "env_lb_kl", "env_lb_eb", "env_lb_bet"]:
        for b, f in frac(MP, col).items():
            F.append(dict(set="mini_adjacent_models", split="verified", board="mini-SWE-agent", method=col,
                          bits=b, frac=f, n=int((MP.bits == b).sum())))
    pd.DataFrame(F).to_csv("cert_fraction_by_bits.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
