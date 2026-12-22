# exec in the python kernel (figure-style skill loaded; apply_figure_style / panel_letter available), cwd = v3/
import json, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, sys
sys.path.insert(0, "harness")
import certs as Cc, agent3 as G3
apply_figure_style(sizes=(8, 7, 6))
cert = pd.read_csv("results/certification_results_v3.csv")
perh = pd.read_csv("results/per_hypothesis_v3.csv")
fresh = pd.read_csv("results/fresh_validation_v3.csv")
COL = {"Coder-1.5B": "#1b6ca8", "Coder-3B": "#c2571a"}
GREY = "#9a9a9a"
DELTA = 0.05

def mcn_counts(n10, n01, N, b):
    xh = np.r_[np.ones(n10), np.zeros(n01), np.zeros(N - n10 - n01)].astype(int)
    x0 = np.r_[np.zeros(n10), np.ones(n01), np.zeros(N - n10 - n01)].astype(int)
    return Cc.mcnemar_gain_lower(xh, x0, DELTA * 2.0 ** (-b))

# ------------------------------------------------------------------ Figure 1: the prior, not the mechanism, decides
fig1, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"wspace": 0.32})
a2 = cert[cert.arm == "2_struct_certaware"].reset_index(drop=True)
bgrid = np.unique(np.r_[np.geomspace(1, 900, 60), 4.0])
for r in a2.itertuples():
    L = [mcn_counts(int(r.n10), int(r.n01), int(r.N), b) * 100 for b in bgrid]
    ax.plot(bgrid, L, color=COL[r.model], lw=0.9, alpha=0.75, ls="-" if r.seed == 0 else ("--" if r.seed == 1 else ":"))
    ax.plot([4], [r.L_mcnemar * 100], "o", color=COL[r.model], ms=4.5, zorder=4)
    lm = cert[(cert.run == r.run) & (cert.arm == "7_arm2_config_LMprice")].iloc[0]
    ax.plot([lm.bits], [lm.L_mcnemar * 100], "o", mfc="white", mec=COL[r.model], ms=4.5, zorder=4)
ft = perh[perh.kind == "freetext"]
ax.scatter(ft.bits, ft.L_mcnemar * 100, s=9, marker="^", color=GREY, zorder=3, lw=0)
ax.axhline(0, color="black", lw=0.6)
ax.set_xscale("log"); ax.set_xlim(0.8, 1100)
ax.set_xticks([1, 4, 10, 100, 1000]); ax.set_xticklabels(["1", "4", "10", "100", "1k"])
ax.set_xlabel("description length charged, b (bits)"); ax.set_ylabel("certified gain lower bound (pp)")
ax.set_title("Same outcomes, different prior price", loc="left")
h = [mpl.lines.Line2D([], [], color=COL[m], lw=1.2, label=m) for m in COL]
h += [mpl.lines.Line2D([], [], marker="o", color="k", ls="", ms=4, label="structured prior (4 bits)"),
      mpl.lines.Line2D([], [], marker="o", mfc="white", mec="k", ls="", ms=4, label="same config, LM price"),
      mpl.lines.Line2D([], [], marker="^", color=GREY, ls="", ms=4, label="free-text proposals")]
ax.legend(handles=h, frameon=False, loc="lower left", fontsize=6)
panel_letter(ax, "a")
# (b) one-sided discordance: n10 vs n01 for every structured config and free-text proposal, all runs
st = perh[(perh.kind == "structured") & (perh.n10 + perh.n01 > 0)]
for m in COL:
    s = st[st.model == m]
    bx.scatter(s.n01, s.n10, s=10, color=COL[m], alpha=0.7, lw=0, label=f"{m} structured")
bx.scatter(ft.n01, ft.n10, s=10, marker="^", color=GREY, lw=0, label="free text")
N = int(a2.N.iloc[0])
n01s = np.arange(0, 121)
for b, ls, lab in ((4, "-", "certifiable at 4 bits (McNemar)"),):
    need = []
    for n01 in n01s:
        lo, hi = 0, N - n01
        while lo < hi:
            mid = (lo + hi) // 2
            if mcn_counts(mid, n01, N, b) > 0: hi = mid
            else: lo = mid + 1
        need.append(lo)
    bx.plot(n01s, need, color="black", lw=0.8, ls=ls, label=lab)
bx.set_xlim(-3, 123); bx.set_ylim(-3, max(st.n10.max(), ft.n10.max()) + 8)
bx.set_xlabel("tasks lost vs default (n01)"); bx.set_ylabel("tasks won vs default (n10)")
bx.set_title("Structured wins are nearly one-sided", loc="left")
bx.legend(frameon=False, fontsize=6, loc="upper right")
panel_letter(bx, "b")
fig1.savefig("figures/fig_v3_bitprice.pdf", bbox_inches="tight"); fig1.savefig("figures/fig_v3_bitprice.png", dpi=300, bbox_inches="tight")

# ------------------------------------------------------------------ Figure 2: fresh-task validation
fig2, (cx, dx) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"wspace": 0.42})
runs = list(a2.run)
ylab = [f"{r.model} s{r.seed}" for r in a2.itertuples()]
for i, r in enumerate(a2.itertuples()):
    fr = fresh[(fresh.run == r.run) & (fresh.arm == "2_struct_certaware") & (fresh.quantity == "gain")].iloc[0]
    y = len(runs) - 1 - i
    c = COL[r.model]
    cx.plot([fr.certified_LB * 100, fr.search_estimate * 100], [y + 0.12] * 2, color=c, lw=1, alpha=0.6)
    cx.plot(fr.certified_LB * 100, y + 0.12, "o", color=c, ms=4.5)
    cx.plot(fr.search_estimate * 100, y + 0.12, "o", mfc="white", mec=c, ms=4.5)
    cx.plot(fr.fresh_estimate * 100, y - 0.12, "D", color="black", ms=3.5)
cx.axvline(0, color="black", lw=0.6)
cx.set_yticks(range(len(runs))); cx.set_yticklabels(ylab[::-1])
cx.set_xlabel("gain over default (pp)")
cx.set_title("Certified gains hold on sealed tasks", loc="left")
cx.legend(handles=[mpl.lines.Line2D([], [], marker="o", color="k", ls="", ms=4, label="certified bound (4 bits)"),
                   mpl.lines.Line2D([], [], marker="o", mfc="white", mec="k", ls="", ms=4, label="search tasks"),
                   mpl.lines.Line2D([], [], marker="D", color="k", ls="", ms=3.5, label="fresh tasks")],
          frameon=False, fontsize=6, loc="lower right", borderaxespad=0.2)
cx.set_xlim(-0.8, 30); cx.set_xticks([0, 5, 10, 15, 20])
panel_letter(cx, "a")
pr = fresh[fresh.prereg].copy()
pr["grp"] = np.where(pr.quantity == "gain", 2, np.where(pr.arm.str.startswith("1_"), 0, 1))
pr["margin"] = (pr.fresh_estimate - pr.certified_LB) * 100
rng = np.random.default_rng(0)
for gi in (0, 1, 2):
    s_ = pr[pr.grp == gi]
    if gi == 1: s_ = s_[s_.arm.str.startswith("2_")]   # arms 2 and 3 selected the same configuration in every run
    if gi == 2: s_ = s_[s_.arm.str.startswith("2_")]
    x = gi + rng.uniform(-0.12, 0.12, len(s_))
    dx.scatter(x, s_.margin, s=16, c=[COL[m] for m in s_.model], lw=0, zorder=3)
dx.axhline(0, color="black", lw=0.7)
dx.set_xticks([0, 1, 2]); dx.set_xticklabels(["default\nsuccess (0 bits)", "selected config\nsuccess (4 bits)", "selected config\ngain (4 bits)"])
dx.set_ylabel("fresh estimate minus bound (pp)")
dx.set_xlim(-0.5, 2.5); dx.margins(y=0.08)
dx.set_title("One bound in 18 exceeds its fresh estimate", loc="left")
dx.legend(handles=[mpl.lines.Line2D([], [], marker="o", color=COL[m], ls="", ms=4, label=m) for m in COL], frameon=False, fontsize=6, loc="upper right")
panel_letter(dx, "b")
fig2.savefig("figures/fig_v3_fresh.pdf", bbox_inches="tight"); fig2.savefig("figures/fig_v3_fresh.png", dpi=300, bbox_inches="tight")
