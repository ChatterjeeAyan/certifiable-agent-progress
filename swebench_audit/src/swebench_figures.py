"""Figures and LaTeX tables for the SWE-bench retrospective certification.
Run after swebench_certify.py and swebench_progress.py.  Call apply_figure_style()
(figure-style skill) in the kernel before exec'ing this file."""
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
import certbounds as cb

DELTA = 0.05
C = pd.read_csv("cert_submissions.csv", parse_dates=["date"])
J = pd.read_csv("cert_sota_jumps.csv", parse_dates=["new_date", "prev_date"])
P = pd.read_csv("cert_pairs_same_model.csv")
MP = pd.read_csv("cert_pairs_mini_adjacent.csv")
F = pd.read_csv("cert_fraction_by_bits.csv")
CH = pd.read_csv("cert_chain.csv", parse_dates=["to_date"])
LBK = pd.read_csv("cert_lookback.csv", parse_dates=["new_date"])
H = pd.read_csv("repo_heterogeneity.csv")
HO = pd.read_csv("cert_holdout.csv")
S = pd.read_csv("swebench_submissions.csv", parse_dates=["date"])
T = pd.read_parquet("swebench_tidy.parquet")

COL = {"point": "#222222", "task": "#1f5fa8", "task8": "#6fa3d9", "env": "#c46a1a", "env8": "#e8b27d",
       "kl": "#7a7a7a"}
BITS = [0, 8, 16, 32, 64]


def frontier(x):
    return np.maximum.accumulate(np.asarray(x, float))


# ===================================================================== Figure 1
def fig_leaderboard():
    v = C[C.split == "verified"].sort_values(["date", "submission"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.scatter(v.date, v.rate, s=9, color="#bbbbbb", lw=0, zorder=1, label="submission (point estimate)")
    for col, key, lab in [("rate", "point", "best point estimate so far"),
                          ("lb_cp", "task", "certified, task level, fixed system (b=0)"),
                          ("lb_kl_b8", "task8", "certified, task level, leaderboard budget (b=8)"),
                          ("env_lb_bet_b0", "env", "certified, repository level (b=0)"),
                          ("env_lb_bet_b8", "env8", "certified, repository level (b=8)")]:
        ax.step(v.date, frontier(v[col]), where="post", color=COL[key], lw=1.6 if key == "point" else 1.3,
                label=lab, zorder=3)
    ax.axhline(0, color="#999999", lw=0.6, zorder=0)
    ax.set_ylabel("SWE-bench Verified success rate")
    ax.set_xlabel("submission date")
    ax.set_ylim(-0.02, 0.85)
    ax.margins(x=0.02)
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    ax.set_title("Certified state of the art trails the leaderboard; repository-level certificates stall",
                 loc="left")
    fig.tight_layout()
    return fig


# ===================================================================== Figure 2
def fig_fraction():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    sets = [("sota_jumps_since2024", "verified", "all", "SOTA jumps since 2024\n(n={n})"),
            ("same_model_pairs", "verified", "all", "same model, different scaffold\n(n={n} pairs)"),
            ("mini_adjacent_models", "verified", "mini-SWE-agent", "mini-SWE-agent, adjacent models\n(n={n} pairs)")]
    meths = [("lb_cp_disc", "task, exact paired (CP)", COL["task"], "-o"),
             ("lb_bet", "task, betting", COL["task8"], "--s"),
             ("lb_kl", "task, kl (Maurer)", COL["kl"], ":^"),
             ("env_lb_bet", "repository, betting", COL["env"], "-D"),
             ("env_lb_kl", "repository, kl", COL["env8"], ":v")]
    for ax, (st, sp, bd, title) in zip(axes, sets):
        g = F[(F.set == st) & (F.split == sp) & (F.board == bd)]
        n = int(g.n.iloc[0])
        for m, lab, c, sty in meths:
            gg = g[g.method == m].sort_values("bits")
            if len(gg) == 0:
                continue
            ax.plot(gg.bits, 100 * gg.frac, sty, color=c, ms=3.5, lw=1.2, label=lab)
        ax.set_xticks(BITS)
        ax.set_xlabel("adaptivity budget b (bits)")
        ax.set_title(title.format(n=n), loc="left", fontsize=7)
        ax.set_ylim(-3, 70)
    axes[0].set_ylabel("certifiable at δ=0.05 (%)")
    hl = {}
    for a in axes:
        for h_, l_ in zip(*a.get_legend_handles_labels()):
            hl.setdefault(l_, h_)
    axes[1].legend([hl[m[1]] for m in meths if m[1] in hl], [m[1] for m in meths if m[1] in hl],
                   loc="upper right", frameon=False, fontsize=6)
    fig.tight_layout()
    return fig


# ===================================================================== Figure 3
def fig_width_heterogeneity():
    fig = plt.figure(figsize=(7.0, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.35)
    # (a) repository shares and success spread, Verified
    ax = fig.add_subplot(gs[0])
    h = H[H.split == "verified"].sort_values("n_tasks", ascending=True)
    v = T[(T.split == "verified")].groupby(["submission", "repo"]).resolved.mean().unstack()
    y = np.arange(len(h))
    ax.barh(y, h.share * 100, color="#d9d9d9", height=0.7, label="share of the 500 tasks (%)")
    for i, r in enumerate(h.repo):
        ax.text(h.share.iloc[i] * 100 + 1, i, f"n={h.n_tasks.iloc[i]}", va="center", fontsize=5.5, color="#555555")
    ax.set_yticks(y); ax.set_yticklabels(h.repo, fontsize=6)
    ax.set_xlabel("share of Verified tasks (%)")
    ax.set_xlim(0, 60)
    ax.set_title("Django is 46% of Verified; 3 repositories hold ≤ 8 tasks", loc="left", fontsize=7)
    # (b) half-widths by estimand
    ax2 = fig.add_subplot(gs[1])
    cv = C[C.split == "verified"]
    cols = [("rate", "lb_cp", "task\nb=0", COL["task"]), ("rate", "lb_kl_b8", "task\nb=8", COL["task8"]),
            ("env_mean", "env_lb_bet_b0", "repository\nb=0", COL["env"]),
            ("env_mean", "env_lb_bet_b8", "repository\nb=8", COL["env8"])]
    rng = np.random.default_rng(0)
    for i, (pt, lbc, lab, c) in enumerate(cols):
        w = (cv[pt] - cv[lbc]).values
        ax2.scatter(i + rng.uniform(-0.18, 0.18, len(w)), w, s=5, color=c, alpha=0.6, lw=0)
        ax2.plot([i - 0.28, i + 0.28], [np.median(w)] * 2, color="#222222", lw=1.4)
        ax2.text(i + 0.3, np.median(w), f"{np.median(w):.2f}", va="center", fontsize=6)
    ax2.set_xticks(range(len(cols))); ax2.set_xticklabels([c[2] for c in cols], fontsize=6)
    ax2.set_ylabel("point estimate − certificate")
    ax2.set_xlim(-0.5, 3.7)
    ax2.set_title(f"Certificate gap per Verified submission (n={len(cv)})", loc="left", fontsize=7)
    return fig


# ===================================================================== Figure 4
def fig_bit_frontier():
    """Largest bit budget at which a repository-level improvement can be certified
    with n clusters even when every cluster improves by the maximum (+1)."""
    ns = np.arange(4, 101)
    b_kl = ns * np.log(2) / np.log(2) - np.log2(2 * np.sqrt(ns) / DELTA)  # c < ln2  <=>  b < n - log2(2 sqrt n / delta)
    b_imp = ns - np.log2(1 / DELTA)                                         # Rademacher null, monotone tests
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.plot(ns, b_imp, color="#222222", lw=1.4, label="any monotone test (bound)")
    ax.plot(ns, b_kl, color=COL["env8"], lw=1.2, ls=":", label="kl (Maurer) certificate")
    # betting with all-ones data, evaluated numerically on a coarse grid
    nb = [6, 8, 10, 12, 16, 20, 30, 42, 60, 80, 100]
    bb = []
    for n in nb:
        lo, hi = 0.0, float(n)
        for _ in range(20):
            mid = (lo + hi) / 2
            ok = 2 * cb.betting_lower(np.ones(n), DELTA, mid, n_perm=1, grid=4001) - 1 > 0
            lo, hi = (mid, hi) if ok else (lo, mid)
        bb.append(lo)
    ax.plot(nb, bb, "o-", color=COL["env"], ms=3, lw=1.0, label="betting certificate")
    for n, lab in [(12, "Verified / Lite\n(12 repos)"), (42, "Multilingual\n(42 repos)")]:
        ax.axvline(n, color="#bbbbbb", lw=0.7, zorder=0)
        ax.text(n + 1, 78, lab, fontsize=5.5, va="top")
    ax.axhline(8, color=COL["task"], lw=0.8, ls="--")
    ax.text(100, 9.5, "b=8: union over 182 submissions", fontsize=5.5, ha="right", color=COL["task"])
    ax.set_xlabel("number of repositories (clusters) n")
    ax.set_ylabel("max. certifiable budget b (bits)")
    ax.set_ylim(-5, 100); ax.set_xlim(0, 102)
    ax.legend(loc="center right", frameon=False, fontsize=5.5, bbox_to_anchor=(1.0, 0.33))
    ax.set_title("Even perfect per-repo gains need b < n − 4.3", loc="left", fontsize=7)
    fig.tight_layout()
    return fig, pd.DataFrame(dict(n=nb, max_bits_betting_all_ones=bb))


# ===================================================================== LaTeX tables
def tex_tables():
    out = {}
    # Table 1: data and per-submission certificates
    rows = []
    for sp in ["verified", "lite", "multilingual"]:
        s = S[S.split == sp]; c = C[C.split == sp]; h = H[H.split == sp]
        rows.append(dict(Split=sp.capitalize(), Subs=len(s), Parsed=len(c), Tasks=int(h.n_tasks.sum()),
                         Repos=len(h), MaxShare=f"{100*h.share.max():.0f}\\%",
                         Rate=f"{100*c.rate.median():.1f}", CP=f"{100*c.lb_cp.median():.1f}",
                         KL8=f"{100*c.lb_kl_b8.median():.1f}", KL64=f"{100*c.lb_kl_b64.median():.1f}",
                         Env=f"{100*c.env_mean.median():.1f}", EnvBet=f"{100*c.env_lb_bet_b0.median():.1f}",
                         EnvBet8=f"{100*c.env_lb_bet_b8.median():.1f}", Deff=f"{c.deff.median():.2f}"))
    t = pd.DataFrame(rows)
    hdr = ("\\begin{tabular}{lrrrrrrrrrrrrr}\n\\toprule\n"
           "& \\multicolumn{6}{c}{data} & \\multicolumn{4}{c}{task level (median, \\%)} & \\multicolumn{3}{c}{repository level (median, \\%)} \\\\\n"
           "\\cmidrule(lr){2-7}\\cmidrule(lr){8-11}\\cmidrule(lr){12-14}\n"
           "Split & subs. & parsed & tasks & repos & max share & deff & $\\hat\\mu$ & CP & kl $b{=}8$ & kl $b{=}64$ & $\\hat\\mu_{\\rm env}$ & bet & bet $b{=}8$ \\\\\n\\midrule\n")
    body = "".join(f"{r.Split} & {r.Subs} & {r.Parsed} & {r.Tasks} & {r.Repos} & {r.MaxShare} & {r.Deff} & {r.Rate} & {r.CP} & {r.KL8} & {r.KL64} & {r.Env} & {r.EnvBet} & {r.EnvBet8} \\\\\n" for r in t.itertuples())
    out["tab_swebench_data.tex"] = hdr + body + "\\bottomrule\n\\end{tabular}\n"
    # Table 2: fraction certifiable
    lab = {"lb_cp_disc": "task, exact paired (CP)", "lb_bet": "task, betting", "lb_kl": "task, kl", "lb_eb": "task, emp.\\ Bernstein",
           "env_lb_bet": "repo, betting", "env_lb_kl": "repo, kl", "env_lb_eb": "repo, emp.\\ Bernstein"}
    setlab = {"sota_jumps_since2024": "SOTA jumps since 2024", "same_model_pairs": "same model, diff.\\ scaffold",
              "mini_adjacent_models": "mini-SWE-agent, adjacent models"}
    s = "\\begin{tabular}{llrrrrrr}\n\\toprule\nComparison set & certificate & $n$ & $b{=}0$ & 8 & 16 & 32 & 64 \\\\\n\\midrule\n"
    for (st, sp, bd) in [("sota_jumps_since2024", "verified", "all"), ("sota_jumps_since2024", "lite", "all"),
                         ("sota_jumps_since2024", "multilingual", "all"), ("same_model_pairs", "verified", "all"),
                         ("same_model_pairs", "lite", "all"), ("mini_adjacent_models", "verified", "mini-SWE-agent")]:
        g = F[(F.set == st) & (F.split == sp) & (F.board == bd)]
        first = True
        for m in lab:
            gg = g[g.method == m].sort_values("bits")
            if len(gg) == 0:
                continue
            name = f"{setlab[st]} ({sp.capitalize()})" if first else ""
            s += f"{name} & {lab[m]} & {int(gg.n.iloc[0])} & " + " & ".join(f"{100*x:.0f}" for x in gg.frac) + " \\\\\n"
            first = False
        s += "\\midrule\n"
    out["tab_swebench_certifiable_fraction.tex"] = s.removesuffix("\\midrule\n") + "\\bottomrule\n\\end{tabular}\n"
    # Table 3: certified chain lengths
    ch = CH.copy(); ch["step"] = ch.to.notna().astype(int)
    cl = ch.groupby(["split", "board", "method", "bits"]).step.sum().unstack("bits")
    pe = J[J.bits == 0].groupby(["split", "board"]).size()
    s = "\\begin{tabular}{lllrrrrr}\n\\toprule\nSplit & board & certificate & \\multicolumn{5}{c}{certified SOTA steps at $b=$ 0 / 8 / 16 / 32 / 64} \\\\\n\\midrule\n"
    ml = {"task_cp_disc": "task, exact paired", "task_bet": "task, betting", "env_bet": "repo, betting"}
    for (sp, bd), npe in pe.items():
        s += f"{sp.capitalize()} & {bd} & point estimate & \\multicolumn{{5}}{{c}}{{{npe}}} \\\\\n"
        for m in ["task_cp_disc", "task_bet", "env_bet"]:
            s += f" & & {ml[m]} & " + " & ".join(str(int(x)) for x in cl.loc[(sp, bd, m)].values) + " \\\\\n"
    out["tab_swebench_certified_chain.tex"] = s + "\\bottomrule\n\\end{tabular}\n"
    # Table 4 (appendix): Verified SOTA jumps
    j = J[(J.split == "verified") & (J.board == "all")].pivot_table(index=["new_date", "new", "prev", "new_rate", "prev_rate", "n10", "n01"],
                                                                     columns="bits", values=["lb_cp_disc", "lb_bet", "env_diff", "env_lb_bet"]).reset_index()
    s = ("\\begin{tabular}{llrrrrrrrr}\n\\toprule\ndate & new SOTA & $\\hat\\mu$ & $\\Delta$ & $n_{10}/n_{01}$ & CP $b{=}0$ & CP $b{=}8$ & bet $b{=}0$ & $\\Delta_{\\rm env}$ & env bet $b{=}0$ \\\\\n\\midrule\n")
    for _, r in j.iterrows():
        nm = r[("new", "")].replace("_", "\\_")
        nm = nm if len(nm) < 44 else nm[:41] + "..."
        s += (f"{r[('new_date','')].date()} & \\texttt{{{nm}}} & {100*r[('new_rate','')]:.1f} & {100*(r[('new_rate','')]-r[('prev_rate','')]):.1f} & "
              f"{int(r[('n10','')])}/{int(r[('n01','')])} & {100*r[('lb_cp_disc',0)]:.1f} & {100*r[('lb_cp_disc',8)]:.1f} & {100*r[('lb_bet',0)]:.1f} & "
              f"{100*r[('env_diff',0)]:.1f} & {100*r[('env_lb_bet',0)]:.1f} \\\\\n")
    out["tab_swebench_verified_sota_jumps.tex"] = s + "\\bottomrule\n\\end{tabular}\n"
    for k, v in out.items():
        open(k, "w").write(v)
    return list(out)


# ===================================================================== v2 additions (refresh, Dec 2026)
LAST_RECORD = pd.Timestamp("2025-12-05")   # verified below from data, asserted in fig_leaderboard_v2


def fig_leaderboard_v2():
    """Figure 1 with the analysis window made explicit: shaded span from the last Verified
    record to the latest public submission."""
    fig = fig_leaderboard()
    ax = fig.axes[0]
    v = C[C.split == "verified"]
    rec = v.loc[v.rate == v.rate.max(), "date"].min()
    assert rec == LAST_RECORD, rec
    last = S.loc[S.split == "verified", "date"].max()
    sv = S[S.split == "verified"]
    n26 = int((sv.date.dt.year == 2026).sum())
    tie = v.loc[(v.rate == v.rate.max()) & (v.date > rec), "date"]
    best26 = v.loc[v.date.dt.year == 2026, "rate"].max()
    ax.axvspan(rec, last, color="#eeeeee", zorder=0, lw=0)
    ax.text(rec + (last - rec) / 2, 0.04,
            f"no new record after {rec:%-d %b %Y}" + (f"\n(tied {tie.min():%-d %b %Y})" if len(tie) else "") +
            f"\n{n26} submissions in 2026, best {100*best26:.1f}%\nlatest {last:%-d %b %Y}",
            ha="center", va="bottom", fontsize=6, color="#555555")
    return fig


def fig_mini_board():
    """mini-SWE-agent board (Verified): point-estimate SOTA and greedy certified chains."""
    import matplotlib.dates as mdates
    ok_ = S[(S.split == "verified") & S.is_mini & (S.status == "ok")].sort_values(["date", "submission"])
    exc = S[(S.split == "verified") & S.is_mini & (S.status != "ok")]
    end = S.loc[S.split == "verified", "date"].max() + pd.Timedelta(days=10)
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.scatter(ok_.date, ok_.rate, s=10, color="#bbbbbb", lw=0, zorder=1, label="mini-SWE-agent submission")
    ax.scatter(exc.date, exc.reported_resolved / 100, s=14, facecolor="none", edgecolor="#888888", lw=0.7, zorder=1,
               label="excluded (no or inconsistent per-instance file), reported rate")
    # point-estimate frontier
    d = list(ok_.date) + [end]; r = list(np.maximum.accumulate(ok_.rate.values)); r.append(r[-1])
    ax.step(d, r, where="post", color=COL["point"], lw=1.6, label="best point estimate so far", zorder=3)
    styles = [(0, COL["task"], "-", "certified chain, task level, exact paired, b=0"),
              (8, COL["task8"], "--", "certified chain, b=8"),
              (16, "#9cc3e6", ":", "certified chain, b=16")]
    first = ok_.iloc[0]
    for b, c, ls, lab in styles:
        st = CH[(CH.split == "verified") & (CH.board == "mini-SWE-agent") & (CH.method == "task_cp_disc") &
                (CH.bits == b) & CH.to.notna()].sort_values("to_date")
        dd = [first.date] + list(st.to_date) + [end]
        rr = [first.rate] + list(st.to_rate) + [st.to_rate.iloc[-1] if len(st) else first.rate]
        ax.step(dd, rr, where="post", color=c, ls=ls, lw=1.3, label=lab, zorder=4)
        ax.scatter(st.to_date, st.to_rate, s=16, color=c, zorder=5, lw=0)
    # annotate the 2026 b=0 step
    s26 = CH[(CH.board == "mini-SWE-agent") & (CH.method == "task_cp_disc") & (CH.bits == 0) &
             (CH.to_date >= "2026-01-01")].iloc[0]
    ax.annotate(f"17 Feb 2026: {100*s26.frm_rate:.1f}% → {100*s26.to_rate:.1f}%\npaired lower bound +{100*s26.lb:.1f} pts (b=0)",
                xy=(s26.to_date, s26.to_rate), xytext=(pd.Timestamp("2026-04-01"), 0.50), fontsize=6,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555"), ha="left")
    ax.set_ylabel("SWE-bench Verified success rate")
    ax.set_xlabel("submission date")
    ax.set_ylim(0, 0.85); ax.set_xlim(pd.Timestamp("2025-07-01"), end + pd.Timedelta(days=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="lower right", frameon=False, fontsize=6)
    n_rec = int(((J.split == "verified") & (J.board == "mini-SWE-agent") & (J.bits == 0)).sum())
    n_b0 = int(((CH.board == "mini-SWE-agent") & (CH.method == "task_cp_disc") & (CH.bits == 0) & CH.to.notna()).sum())
    ax.set_title(f"mini-SWE-agent: {n_rec} point-estimate records; certified chain (b=0) has "
                 f"{n_b0} steps, the last on {s26.to_date:%-d %b %Y}", loc="left")
    fig.tight_layout()
    return fig


def fig_holdout_splits():
    D = pd.read_csv("holdout_random_splits.csv")
    v = D[(D.split == "verified") & (D.kind == "random")]
    sha = D[(D.split == "verified") & (D.kind == "sha256")].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.2, 1.0], wspace=0.3))
    ax = axes[0]
    for b, c in [(0, COL["task"]), (8, COL["task8"]), (16, "#9cc3e6")]:
        ax.scatter(100 * v.frac_holdout_easier, 100 * v[f"frac_full_gt_holdout_cp_b{b}"], s=4, color=c, alpha=0.5,
                   lw=0, label=f"random split, b={b}")
        ax.scatter([100 * sha.frac_holdout_easier], [100 * sha[f"frac_full_gt_holdout_cp_b{b}"]], s=30, marker="*",
                   color=c, edgecolor="#222222", lw=0.5, zorder=5)
    ax.scatter([], [], s=30, marker="*", color="white", edgecolor="#222222", lw=0.5, label="SHA-256 split")
    ax.set_xlabel("submissions whose held-out half is easier (%)")
    ax.set_ylabel("full-sample certificate larger (%)")
    ax.legend(loc="center", bbox_to_anchor=(0.6, 0.42), frameon=False, fontsize=6)
    ax.set_title("Which certificate wins depends on the split's difficulty", loc="left")
    ax.margins(0.04)
    ax = axes[1]
    rng = np.random.default_rng(0)
    for i, (b, c) in enumerate([(0, COL["task"]), (8, COL["task8"]), (16, "#9cc3e6")]):
        x = 100 * v[f"frac_full_gt_holdout_cp_b{b}"].values
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(x)), x, s=3, color=c, alpha=0.5, lw=0)
        ax.plot([i - 0.3, i + 0.3], [x.mean()] * 2, color="#222222", lw=1.4)
        ax.text(i + 0.33, x.mean(), f"{x.mean():.1f}", va="center", fontsize=6)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["b=0", "b=8", "b=16"])
    ax.set_xlim(-0.5, 2.8)
    ax.set_ylabel("full-sample certificate larger (%)")
    ax.set_title("Full sample wins at b=0, holdout at b≥8", loc="left")
    fig.tight_layout()
    return fig


def tex_tables_v2():
    out = {}
    # mini-SWE-agent board: point-estimate records and certified-chain membership
    m = J[(J.split == "verified") & (J.board == "mini-SWE-agent")]
    ch = CH[(CH.split == "verified") & (CH.board == "mini-SWE-agent") & (CH.method == "task_cp_disc") & CH.to.notna()]
    s = ("\\begin{tabular}{lllrrrrrl}\n\\toprule\n"
         "date & new record & previous record & $\\hat\\mu$ & $\\Delta$ & $n_{10}/n_{01}$ & CP $b{=}0$ & CP $b{=}8$ & in certified chain at $b=$ \\\\\n\\midrule\n")
    short = lambda x: "\\texttt{" + x.split("_", 1)[1].replace("_", "\\_")[:34] + "}"
    for new, g in m.groupby("new", sort=False):
        r0 = g[g.bits == 0].iloc[0]; r8 = g[g.bits == 8].iloc[0]
        inch = sorted(ch.loc[ch.to == new, "bits"].astype(int).tolist())
        s += (f"{r0.new_date.date()} & {short(new)} & {short(r0.prev)} & {100*r0.new_rate:.1f} & {100*(r0.new_rate-r0.prev_rate):.1f} & "
              f"{int(r0.n10)}/{int(r0.n01)} & {100*r0.lb_cp_disc:.1f} & {100*r8.lb_cp_disc:.1f} & "
              f"{', '.join(map(str, inch)) if inch else '--'} \\\\\n")
    s += "\\midrule\n\\multicolumn{9}{l}{\\emph{Certified-chain steps whose baseline is not the previous record:}} \\\\\n"
    rec_pairs = set(zip(m.new, m.prev))
    for _, r in ch.sort_values(["bits", "to_date"]).iterrows():
        if (r.to, r.frm) in rec_pairs:
            continue
        s += (f"{r.to_date.date()} & {short(r.to)} & {short(r.frm)} & {100*r.to_rate:.1f} & {100*(r.to_rate-r.frm_rate):.1f} & "
              f"\\multicolumn{{3}}{{l}}{{lower bound {100*r.lb:.2f} at $b={int(r.bits)}$}} & {int(r.bits)} \\\\\n")
    out["tab_swebench_mini_board.tex"] = s + "\\bottomrule\n\\end{tabular}\n"
    # holdout over random splits
    Q = pd.read_csv("holdout_random_summary.csv")
    def g(sp, kind, stat, f="{:.1f}", scale=100, ci=True):
        r = Q[(Q.split == sp) & (Q.kind == kind) & (Q.stat == stat)].iloc[0]
        txt = f.format(scale * r["mean"])
        if ci and kind == "random":
            txt += " {\\scriptsize(" + f.format(scale * r.q025) + "--" + f.format(scale * r.q975) + ")}"
        return txt
    s = ("\\begin{tabular}{llrrrrrrr}\n\\toprule\n"
         "Split & partition & $n_{\\rm sub}$ & med.\\ $L_H$ & med.\\ $L_F^{b=0}$ & held-out easier & \\multicolumn{3}{c}{full sample larger at $b=$ 0 / 8 / 16 (\\%)} \\\\\n\\midrule\n")
    for sp in ["verified", "lite", "multilingual"]:
        for kind, lab in [("random", "500 random"), ("sha256", "SHA-256")]:
            nsub = int(Q[(Q.split == sp) & (Q.kind == kind) & (Q.stat == "n_subs")]["mean"].iloc[0])
            s += (f"{sp.capitalize() if kind=='random' else ''} & {lab} & {nsub} & {g(sp,kind,'median_LH',ci=False)} & "
                  f"{g(sp,kind,'median_LF_b0',ci=False)} & {g(sp,kind,'frac_holdout_easier',f='{:.0f}')} & "
                  f"{g(sp,kind,'frac_full_gt_holdout_cp_b0')} & {g(sp,kind,'frac_full_gt_holdout_cp_b8')} & "
                  f"{g(sp,kind,'frac_full_gt_holdout_cp_b16')} \\\\\n")
    out["tab_swebench_holdout_splits.tex"] = s + "\\bottomrule\n\\end{tabular}\n"
    for k, v in out.items():
        open(k, "w").write(v)
    return list(out)
