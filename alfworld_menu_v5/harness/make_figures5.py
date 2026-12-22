"""Figure for Study A5: (a) S6 scene subsampling (pre-registered), (b) exploratory subsampling at a fixed number of
tasks: n scenes x 72/n games, fraction of draws in which the selection rule certifies at the scene level (solid) and the
McNemar task-level bound of the selected configuration certifies (dashed), both at 4 bits.
Reads results/a5_subsample.csv (analysis5.py) and results/a5_explore_fixedN.csv (explore_fixedN5.py).
Writes figures/fig_a5.pdf and figures/fig_a5.png (inside alfworld_menu_v5/) and ../figures/fig_a5.pdf if that folder exists.
Usage: python harness/make_figures5.py
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import glob, json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certs5 as C

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
COL = {"7B": "#257de0", "14B": "#f47230", "32B": "#00b894"}       # validated categorical slots 1-3
MK = {"7B": "o", "14B": "s", "32B": "^"}
NAME = {"qwen7b": "7B", "qwen14b": "14B", "qwen32b": "32B"}
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42})


def main():
    S = pd.read_csv(os.path.join(R, "a5_subsample.csv"))
    S["agent"] = S.agent.map(NAME).fillna(S.agent)
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.25, 1.6), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.35), sharey=False)

    # (a) certified fraction vs number of scenes
    curve = S.assign(cert=S.L_env_bet > 0).groupby(["agent", "n"]).cert.mean().reset_index()
    ns = sorted(curve.n.unique())
    a.axvline(12, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
    a.text(13, 1.02, "12 = SWE-bench\nrepositories", color=INK2, fontsize=5.5, va="bottom", ha="left")
    ends = []
    for ag in ["7B", "14B", "32B"]:
        c = curve[curve.agent == ag].sort_values("n")
        if c.empty:
            continue
        a.plot(c.n, c.cert, color=COL[ag], lw=1.4, marker=MK[ag], ms=3.2, mec="white", mew=0.5, zorder=3)
        ends.append([ag, c.cert.iloc[-1]])
    # direct labels at the right end, nudged apart
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.09)
    for ag, y in ends:
        a.text(ns[-1] + 3, y, ag, color=INK, fontsize=6, va="center")
    a.set_xticks(ns); a.set_xlim(ns[0] - 4, ns[-1] + 13)
    a.set_ylim(-0.03, 1.2); a.set_yticks([0, 0.5, 1])
    a.set_xlabel("search scenes $n$")
    a.set_ylabel("fraction certified (4 bits)")
    a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_title("(a) subsampled scenes", fontsize=7, loc="left", color=INK)

    # (b) exploratory: N = 72 tasks fixed, n scenes x 72/n games (results/a5_explore_fixedN.csv)
    F = pd.read_csv(os.path.join(R, "a5_explore_fixedN.csv"))
    F["agent"] = F.agent.map(NAME).fillna(F.agent)
    fe = F.groupby(["agent", "n"])[["env_certified", "task_certified"]].mean().reset_index()
    nf = sorted(fe.n.unique())
    b.axvline(12, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ends = []
    for ag in ["7B", "14B", "32B"]:
        c = fe[fe.agent == ag].sort_values("n")
        if c.empty:
            continue
        b.plot(c.n, c.env_certified, color=COL[ag], lw=1.4, marker=MK[ag], ms=3.2, mec="white", mew=0.5, zorder=3)
        b.plot(c.n, c.task_certified, color=COL[ag], lw=0.9, ls=(0, (3, 1.5)), marker=MK[ag], ms=2.4, mfc="white",
               mew=0.6, zorder=2)
        ends.append([ag, c.env_certified.iloc[-1]])
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.09)
    for ag, y in ends:
        b.text(nf[-1] + 3, y, ag, color=INK, fontsize=6, va="center")
    from matplotlib.lines import Line2D
    b.legend([Line2D([], [], color=INK2, lw=1.4), Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 1.5)))],
             ["scene level", "task level"], fontsize=5.5, frameon=False, loc="lower right", bbox_to_anchor=(1.06, 0.17),
             handlelength=1.5, handletextpad=0.4, borderaxespad=0, labelspacing=0.2)
    b.set_xticks(nf); b.set_xlim(nf[0] - 4, nf[-1] + 13)
    b.set_ylim(-0.03, 1.2); b.set_yticks([0, 0.5, 1])
    b.set_xlabel("scenes $n$ ($N=72$ tasks)")
    b.grid(axis="y", color=GRID, lw=0.5); b.set_axisbelow(True)
    for s_ in ("top", "right"):
        b.spines[s_].set_visible(False)
    b.set_title("(b) fixed task count", fontsize=7, loc="left", color=INK)

    outdir = os.path.join(HERE, "figures"); os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"fig_a5.{ext}"), bbox_inches="tight", dpi=300)
    top = os.path.join(os.path.dirname(HERE), "figures")
    if os.path.isdir(top):
        fig.savefig(os.path.join(top, "fig_a5.pdf"), bbox_inches="tight")
    print("wrote", outdir)


if __name__ == "__main__":
    main()
