"""Figures + LaTeX tables for the positive-method experiment. Run in the analysis kernel after the figure-style skill
is loaded (apply_figure_style, panel_letter available):  exec(open('harness/make_figures.py').read())
Reads results/{certification_results_v2,per_hypothesis_v2,frontier_v2}.csv.
"""
import math, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
apply_figure_style(sizes=(8, 7, 6))
R = pd.read_csv("results/certification_results_v2.csv"); H = pd.read_csv("results/per_hypothesis_v2.csv")
F = pd.read_csv("results/frontier_v2.csv")
MODELS = [m for m in ["Coder-0.5B", "Coder-1.5B", "Coder-3B"] if m in set(R.model)]
MCOL = {"Coder-0.5B": "#9ecae1", "Coder-1.5B": "#3182bd", "Coder-3B": "#08306b"}
FOCAL = "#d95f02"; GREY = "#8c8c8c"
B_STRUCT = math.log2(12)

# ---------------- Figure A: bit cost vs certified gain frontier ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.36))
ax = axs[0]
for m in MODELS:
    for s, d in F[(F.model == m) & (F.which == "structured_cert_aware")].groupby("seed"):
        d = d[d.bits >= 1]
        ax.plot(d.bits, d.lcb_gain_task_mcnemar_posthoc * 100, color=MCOL[m], lw=1.0, alpha=0.9)
        ax.plot(d.bits, d.lcb_gain_task_disc * 100, color=MCOL[m], lw=0.8, ls=":", alpha=0.9)
ax.axhline(0, color="k", lw=0.6)
YTOP = max(1.0, float(F[F.which == "structured_cert_aware"].lcb_gain_task_mcnemar_posthoc.max()) * 100 + 1.0); YBOT = -4.0
ax.set_ylim(YBOT, YTOP)
ax.axvline(B_STRUCT, color=FOCAL, lw=0.9); ax.text(B_STRUCT * 1.18, YBOT + 0.25, "structured prior\n(log$_2$12 = 3.6 bits)",
                                                   color=FOCAL, fontsize=6, va="bottom")
lm = H[(H.arm == "structured")].groupby("hid").bits_lm.first()
ax.axvspan(lm.drop("s_r0_e0_f0").min(), lm.max(), color=GREY, alpha=0.15, lw=0)
ax.text(math.sqrt(lm.drop("s_r0_e0_f0").min() * 600), YBOT + 0.25, "same configs\npriced as text\nby the LM", fontsize=6,
        ha="center", va="bottom", color="#444444")
ax.set_xscale("log"); ax.set_xlim(1, 600)
ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("description length b of the selected scaffold (bits)"); ax.set_ylabel("certified task-level gain (pp)")
ax.set_title("Best structured scaffold vs. its bit price", loc="left")
h1 = mpl.lines.Line2D([], [], color="k", lw=1.0, label="exact McNemar (post hoc)")
h2 = mpl.lines.Line2D([], [], color="k", lw=0.8, ls=":", label="discordant-pair (pre-registered)")
hm = [mpl.lines.Line2D([], [], color=MCOL[m], lw=2, label=m) for m in MODELS]
ax.legend(handles=[h1, h2] + hm, frameon=False, loc="upper right", fontsize=6)
ax.set_ylabel("certified task-level gain (pp; floor −4)")
panel_letter(ax, "a")
# panel b: empirical gain of every candidate vs its prior price
ax = axs[1]
for m in MODELS:
    d = H[H.model == m]
    st = d[(d.arm == "structured") & (d.hid != "s_r0_e0_f0")]; ft = d[d.arm == "freetext"]
    ax.scatter(np.full(len(st), B_STRUCT) * np.exp(np.random.default_rng(0).uniform(-0.12, 0.12, len(st))), st.gain * 100,
               s=9, color=MCOL[m], edgecolor="none", alpha=0.85)
    ax.scatter(ft.bits_prior, ft.gain * 100, s=12, marker="^", facecolor="none", edgecolor=MCOL[m], lw=0.8)
ax.axhline(0, color="k", lw=0.6); ax.set_xscale("log"); ax.set_xlim(2, 1000)
ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("prior price of the candidate (bits)"); ax.set_ylabel("empirical gain over default (pp)")
ax.set_title("Search candidates: gain vs. price", loc="left")
ax.legend(handles=[mpl.lines.Line2D([], [], marker="o", ls="", color=GREY, label="structured knob config (K=12)"),
                   mpl.lines.Line2D([], [], marker="^", ls="", mfc="none", mec=GREY, label="free-text proposal (LM prior)")],
          frameon=False, loc="lower left", fontsize=6)
panel_letter(ax, "b")
fig.savefig("figs/fig_bits_frontier.png", dpi=300, bbox_inches="tight"); fig.savefig("figs/fig_bits_frontier.pdf", bbox_inches="tight")

# ---------------- Figure B: certified gain per arm ----------------
ARMS = [("structured_cert_aware", "structured, cert.-aware (3.6 b)"), ("structured_cert_aware_LMprice", "same config, LM price"),
        ("mixture_cert_aware", "mixture prior, cert.-aware"), ("freetext_emp_best", "free text, empirical best"),
        ("freetext_cert_aware", "free text, cert.-aware"), ("holdout_structured", "50/50 holdout, structured"),
        ("holdout_freetext", "50/50 holdout, free text"), ("env_holdout_structured", "family holdout, structured")]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, col, ttl in [(axs[0], "lcb_gain_task_disc", "Discordant-pair (pre-registered)"),
                     (axs[1], "lcb_gain_task_mcnemar_posthoc", "Exact McNemar (post hoc)")]:
    for i, (arm, lab) in enumerate(ARMS):
        d = R[R.arm == arm]
        for j, m in enumerate(MODELS):
            v = d[d.model == m][col].clip(lower=-0.05) * 100
            y = np.full(len(v), i) + (j - (len(MODELS) - 1) / 2) * 0.22
            ax.scatter(v, y, s=12, color=MCOL[m], edgecolor="k" if arm == "structured_cert_aware" else "none", lw=0.4, zorder=3)
    ax.axvline(0, color="k", lw=0.6); ax.axvspan(0, 10, color=FOCAL, alpha=0.06, lw=0)
    ax.set_xlim(-5.4, max(1.0, float((R[col].max()) * 100) + 0.6)); ax.set_title(ttl, loc="left")
    ax.set_xlabel("certified task-level gain (pp; clipped at −5)")
axs[0].set_yticks(range(len(ARMS))); axs[0].set_yticklabels([l for _, l in ARMS]); axs[0].invert_yaxis()
axs[0].legend(handles=[mpl.lines.Line2D([], [], marker="o", ms=4, ls="", color=MCOL[m], label=m) for m in MODELS], frameon=False,
              loc="center", bbox_to_anchor=(0.45, 0.5), fontsize=6)
for a_ in axs: a_.text(0.5, 4.5, "certified\n> 0", ha="center", va="center", fontsize=6, color=FOCAL)
panel_letter(axs[0], "a"); panel_letter(axs[1], "b")
fig.savefig("figs/fig_arms_certified.png", dpi=300, bbox_inches="tight"); fig.savefig("figs/fig_arms_certified.pdf", bbox_inches="tight")

# ---------------- LaTeX table ----------------
def pp(x): return f"{100 * x:+.1f}"
def cert(x): return f"\\textbf{{{100 * x:+.2f}}}" if x > 0 else f"{100 * max(x, -1):+.2f}"
lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.5pt}",
         r"\caption{Certified scaffold-search gains on HumanEval+/MBPP+ ($N=541$ tasks, $\delta=0.05$). Gain = paired task-level "
         r"gain over the default scaffold (percentage points); $L_{\mathrm{dp}}$ = pre-registered discordant-pair certificate; "
         r"$L_{\mathrm{Mc}}$ = exact conditional McNemar certificate (post hoc). Bold = certified $>0$. Bits = prior description "
         r"length of the selected scaffold. Holdout rows select on split A and certify on split B at 0 bits.}",
         r"\label{tab:positive}", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Model & Arm & bits & gain & $n_{10}/n_{01}$ & $L_{\mathrm{dp}}$ & $L_{\mathrm{Mc}}$ \\", r"\midrule"]
SHOW = [("structured_cert_aware", "Structured (cert.-aware)"), ("structured_cert_aware_LMprice", "\\quad same, LM price"),
        ("freetext_emp_best", "Free text (emp.\\ best)"), ("freetext_cert_aware", "Free text (cert.-aware)"),
        ("holdout_structured", "Holdout, structured"), ("holdout_freetext", "Holdout, free text")]
for m in MODELS:
    for s in sorted(R[R.model == m].seed.unique()):
        first = True
        for arm, lab in SHOW:
            r = R[(R.model == m) & (R.seed == s) & (R.arm == arm)].iloc[0]
            lines.append(f"{m + f' s{s}' if first else ''} & {lab} & {r.bits:.1f} & {pp(r.gain)} & {r.n10}/{r.n01} & "
                         f"{cert(r.lcb_gain_task_disc)} & {cert(r.lcb_gain_task_mcnemar_posthoc)} \\\\")
            first = False
        lines.append(r"\addlinespace[2pt]")
lines[-1] = r"\bottomrule"; lines += [r"\end{tabular}", r"\end{table}"]
open("results/table_positive.tex", "w").write("\n".join(lines) + "\n")
print("figures and table written", MODELS)
