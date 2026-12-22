"""Figure 1: how much of the rise of the SWE-bench Verified record is certified.
Reads results/robustness/cumulative_pairs.csv (cumulative_progress.py). Run from swebench_audit/."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as md
P = pd.read_csv("results/robustness/cumulative_pairs.csv"); F = P[P.i == 0].sort_values("j")
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 3, figsize=(6.8, 1.75), gridspec_kw=dict(width_ratios=[1.35, 1.1, 1]))
t = pd.to_datetime(F.to.str[:8]); a = ax[0]; a.grid(True, color=GRID, lw=.5, zorder=0)
run = lambda s: 100 * np.maximum.accumulate(np.maximum(s, 0))
a.step(t, 100 * F.gain, where="post", color=INK, lw=1.2); a.step(t, run(F.dp_pair), where="post", color=BLUE, lw=1.2); a.step(t, 100 * np.maximum(F.prodL_0, 0), where="post", color=ORANGE, lw=1.2)
a.text(t.iloc[-1], 79, "reported", color=INK, ha="right", va="bottom", fontsize=6.3)
a.text(t.iloc[-1], 44, "certified,\nnew tasks", color=BLUE, ha="right", va="center", fontsize=6.3, linespacing=.95)
a.text(t.iloc[-1], 1.5, "certified, new\nrepositories (0 bits)", color=ORANGE, ha="right", va="bottom", fontsize=5.8, linespacing=.95)
a.set_ylim(0, 90); a.set_ylabel("gain since Oct 2023 (points)", labelpad=2); a.xaxis.set_major_locator(md.MonthLocator(bymonth=(1, 7))); a.xaxis.set_major_formatter(md.DateFormatter("%b %y")); a.tick_params(axis="x", labelsize=6); a.set_title("(a)", loc="left", fontsize=7, pad=2)
b = ax[2]; b.grid(True, color=GRID, lw=.5, zorder=0); e = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18]); G = 100 * P.gain; x, y = [], []
for l, h in zip(e[:-1], e[1:]):
    m = (G > l + 1e-9) & (G <= h + 1e-9); x.append((l + h) / 2); y.append((P.dp_pair[m] > 0).mean())
b.plot(x, y, "-o", color=BLUE, lw=1.2, ms=2.6); adj = P[P.lag == 1]
b.plot(100 * adj.gain, np.full(len(adj), -.07), "|", color=INK, ms=4, mew=.6); b.text(18, -.07, "32 records", fontsize=6, ha="right", va="center", color=INK)
b.set_ylim(-.14, 1.05); b.set_xlim(0, 18.5); b.set_xlabel("gain (points)", labelpad=1); b.set_ylabel("share certified", labelpad=2); b.set_title("(c)", loc="left", fontsize=7, pad=2); b.set_xticks([0, 5, 10, 15])
from scipy import stats
c = ax[1]; c.grid(True, color=GRID, lw=.5, zorder=0); x = np.arange(0, 301, 2); al = .05 * 2. ** -x / 2   # 374 wins, 0 losses, 500 tasks: discordant-pair bound
L = 100 * (stats.beta.ppf(al, 374, 127) - stats.beta.isf(al, 1, 500)); c.plot(x, np.where(L > 0, L, np.nan), color=BLUE, lw=1.2); c.axhline(74.8, color=INK, lw=1); c.text(298, 76.5, "reported total rise", fontsize=6.3, ha="right", va="bottom", color=INK)
for u, lab in ((15.0, "pair of public\nsubmissions"), (100, "100 bits")):
    v = 100 * (stats.beta.ppf(.025 * 2. ** -u, 374, 127) - stats.beta.isf(.025 * 2. ** -u, 1, 500)); c.plot([u], [v], "o", color=BLUE, ms=3); c.annotate(f"{lab}: {v:.1f}" if u == 100 else f"{lab}: {v:.1f}", (u, v), xytext=(5, 1), textcoords="offset points", fontsize=6, color=BLUE, va="bottom", linespacing=.95)
c.set_ylim(0, 90); c.set_xlim(0, 300); c.set_xlabel("charge for selection (bits)", labelpad=1); c.set_ylabel("certified gain, new tasks", labelpad=2); c.set_title("(b)", loc="left", fontsize=7, pad=2)
for q in ax: q.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=.3, w_pad=.6); fig.savefig("../figures/fig_certified_progress.pdf"); fig.savefig("../figures/fig_certified_progress.png", dpi=300); print(dict(zip(x, np.round(y, 2))))
