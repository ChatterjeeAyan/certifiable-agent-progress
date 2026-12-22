"""Layout-only variant of the frozen harness/make_figures4.py, written after the runs (8 Dec 2026): the legends of
Fig. 1(b) and Fig. 2(a) overlapped data points, so they are moved below the axes. Data, encodings and colours are
unchanged. python harness/make_figures4_paper.py -> figures/fig_v4_*_paper.pdf
Colours: first three categorical slots of the reference palette (validated all-pairs; legend + labels carry identity).
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
sys.path.insert(0, "harness")
import certs as Cc

mpl.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.labelcolor": "#191919", "text.color": "#191919", "pdf.fonttype": 42, "lines.linewidth": 1.2})
COL = {"Coder-7B": "#257de0", "Coder-14B": "#f47230", "Coder-32B": "#00b894"}
GREY = "#9c9c9c"; INK = "#191919"; GRID = "#e6e6e6"
DELTA = 0.05
os.makedirs("figures", exist_ok=True)
cert = pd.read_csv("results/certification_results_v4.csv")
perh = pd.read_csv("results/per_hypothesis_v4.csv")
fresh = pd.read_csv("results/fresh_validation_v4.csv")
ORDER = {"Coder-7B": 0, "Coder-14B": 1, "Coder-32B": 2}


def mcn_counts(n10, n01, N, b):
    xh = np.r_[np.ones(n10), np.zeros(n01), np.zeros(N - n10 - n01)].astype(int)
    x0 = np.r_[np.zeros(n10), np.ones(n01), np.zeros(N - n10 - n01)].astype(int)
    return Cc.mcnemar_gain_lower(xh, x0, DELTA * 2.0 ** (-b))


def letter(ax, s):
    ax.text(-0.16, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom")


a2 = cert[cert.arm == "2_struct_certaware"].copy()
a2["o"] = a2.model.map(ORDER); a2 = a2.sort_values(["o", "seed"]).reset_index(drop=True)
LS = {0: "-", 1: "--", 2: ":"}

# ---------------------------------------------------------------- Figure 1: price and compute-matching
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"wspace": 0.34})
bgrid = np.unique(np.r_[np.geomspace(1, 1500, 70), 4.0])
for r in a2.itertuples():
    L = [mcn_counts(int(r.n10), int(r.n01), int(r.N), b) * 100 for b in bgrid]
    ax.plot(bgrid, L, color=COL[r.model], lw=0.9, alpha=0.8, ls=LS[r.seed])
    ax.plot([4], [r.L_mcnemar * 100], "o", color=COL[r.model], ms=4.5, mec="white", mew=0.6, zorder=4)
    lm = cert[(cert.run == r.run) & (cert.arm == "7_arm2_config_LMprice")].iloc[0]
    ax.plot([lm.bits], [lm.L_mcnemar * 100], "o", mfc="white", mec=COL[r.model], ms=4.5, zorder=4)
ft = perh[perh.kind == "freetext"]
ax.scatter(ft.bits, ft.L_mcnemar * 100, s=10, marker="^", color=GREY, zorder=3, lw=0)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xscale("log"); ax.set_xlim(0.8, 1600); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_xticks([1, 4, 10, 100, 1000]); ax.set_xticklabels(["1", "4", "10", "100", "1k"])
ax.set_xlabel("description length charged, b (bits)"); ax.set_ylabel("certified gain lower bound (points)")
ax.set_title("Same outcomes, different price", loc="left")
h = [mpl.lines.Line2D([], [], color=COL[m], lw=1.2, label=m) for m in COL]
h += [mpl.lines.Line2D([], [], marker="o", color=INK, ls="", ms=4, label="structured prior (4 bits)"),
      mpl.lines.Line2D([], [], marker="o", mfc="white", mec=INK, ls="", ms=4, label="same config, LM price"),
      mpl.lines.Line2D([], [], marker="^", color=GREY, ls="", ms=4, label="free-text proposals")]
ax.legend(handles=h, frameon=False, loc="lower left")
letter(ax, "a")
# (b) gain and certified bound vs the default and vs the compute-matched default, one row per run
ylab = []
for i, r in enumerate(a2.itertuples()):
    y = len(a2) - 1 - i
    c9 = cert[(cert.run == r.run) & (cert.arm == "9_arm2_vs_computematched")].iloc[0]
    for dy, row, mk in ((0.17, r, "o"), (-0.17, c9, "s")):
        bx.plot([row.L_mcnemar * 100, row.gain * 100], [y + dy] * 2, color=COL[r.model], lw=1.0, alpha=0.7)
        bx.plot(row.L_mcnemar * 100, y + dy, mk, color=COL[r.model], ms=4, mec="white", mew=0.5, zorder=4)
        bx.plot(row.gain * 100, y + dy, mk, mfc="white", mec=COL[r.model], ms=4, zorder=4)
    ylab.append(f"{r.model.replace('Coder-', '')} s{r.seed} (k*={c9.baseline.split('_k')[-1]})")
bx.axvline(0, color=INK, lw=0.6)
bx.set_yticks(range(len(a2))); bx.set_yticklabels(ylab[::-1])
bx.grid(axis="x", color=GRID, lw=0.5); bx.set_axisbelow(True)
bx.set_xlabel("gain of the selected configuration (points)")
bx.set_title("Versus the default and the compute-matched default", loc="left")
bx.legend(handles=[mpl.lines.Line2D([], [], marker="o", color=INK, ls="", ms=4, label="vs default: bound (4 bits)"),
                   mpl.lines.Line2D([], [], marker="o", mfc="white", mec=INK, ls="", ms=4, label="vs default: estimate"),
                   mpl.lines.Line2D([], [], marker="s", color=INK, ls="", ms=4, label="vs compute-matched: bound"),
                   mpl.lines.Line2D([], [], marker="s", mfc="white", mec=INK, ls="", ms=4, label="vs compute-matched: estimate")],
          frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.5)
letter(bx, "b")
fig.savefig("figures/fig_v4_bitprice_paper.pdf", bbox_inches="tight"); fig.savefig("figures/fig_v4_bitprice_paper.png", dpi=250, bbox_inches="tight")

# ---------------------------------------------------------------- Figure 2: sealed-task validation
fig2, (cx, dx) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.4})
for i, r in enumerate(a2.itertuples()):
    fr = fresh[(fresh.run == r.run) & (fresh.arm == "2_struct_certaware") & (fresh.quantity == "gain")]
    if not len(fr): continue
    fr = fr.iloc[0]; y = len(a2) - 1 - i; c = COL[r.model]
    cx.plot([fr.certified_LB * 100, fr.search_estimate * 100], [y + 0.12] * 2, color=c, lw=1, alpha=0.6)
    cx.plot(fr.certified_LB * 100, y + 0.12, "o", color=c, ms=4.5, mec="white", mew=0.5)
    cx.plot(fr.search_estimate * 100, y + 0.12, "o", mfc="white", mec=c, ms=4.5)
    cx.plot(fr.fresh_estimate * 100, y - 0.12, "D", color=INK, ms=3.2)
cx.axvline(0, color=INK, lw=0.6)
cx.set_yticks(range(len(a2))); cx.set_yticklabels([f"{r.model.replace('Coder-', '')} s{r.seed}" for r in a2.itertuples()][::-1])
cx.grid(axis="x", color=GRID, lw=0.5); cx.set_axisbelow(True)
cx.set_xlabel("gain over default (points)"); cx.set_title("Certified gains on sealed tasks", loc="left")
cx.legend(handles=[mpl.lines.Line2D([], [], marker="o", color=INK, ls="", ms=4, label="certified bound (4 bits)"),
                   mpl.lines.Line2D([], [], marker="o", mfc="white", mec=INK, ls="", ms=4, label="search tasks"),
                   mpl.lines.Line2D([], [], marker="D", color=INK, ls="", ms=3.2, label="sealed tasks")],
          frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
letter(cx, "a")
pr = fresh[fresh.prereg].copy()
pr["grp"] = np.where(pr.quantity == "gain", 2, np.where(pr.arm.str.startswith("1_"), 0, 1))
pr = pr[(pr.grp == 0) | pr.arm.str.startswith("2_")]
pr["margin"] = (pr.fresh_estimate - pr.certified_LB) * 100
rng = np.random.default_rng(0)
for gi in (0, 1, 2):
    s_ = pr[pr.grp == gi]
    dx.scatter(gi + rng.uniform(-0.13, 0.13, len(s_)), s_.margin, s=16, c=[COL[m] for m in s_.model], lw=0.4,
               edgecolors="white", zorder=3)
dx.axhline(0, color=INK, lw=0.7)
dx.set_xticks([0, 1, 2]); dx.set_xticklabels(["default\nsuccess (0 bits)", "selected config\nsuccess (4 bits)", "selected config\ngain (4 bits)"])
dx.set_ylabel("sealed estimate minus bound (points)"); dx.set_xlim(-0.5, 2.5); dx.margins(y=0.1)
dx.grid(axis="y", color=GRID, lw=0.5); dx.set_axisbelow(True)
dx.set_title("Bounds below sealed-task estimates", loc="left")
dx.legend(handles=[mpl.lines.Line2D([], [], marker="o", color=COL[m], ls="", ms=4, label=m) for m in COL], frameon=False, loc="upper right")
letter(dx, "b")
fig2.savefig("figures/fig_v4_fresh_paper.pdf", bbox_inches="tight"); fig2.savefig("figures/fig_v4_fresh_paper.png", dpi=250, bbox_inches="tight")
print("figures written")
