"""Figure 1 of the paper: evidence in bits for the 32 SWE-bench Verified record jumps.

x: task-level evidence, -log2 of the exact one-sided sign-test p-value (n10 wins vs n01 losses).
y: repository-level evidence, log2 of the product bet's capital, sum_j log2(1 + D_j) over the 12 repositories.
A claim charged b bits certifies when evidence >= b + log2(1/delta) (delta = 0.05). At the repository level the
product bet can earn at most n = 12 bits, so the b = 8 line (12.32) is out of reach.

Run from swebench_audit/data:  python ../robustness/fig_evidence_bits.py
Writes ../../figures/fig_evidence_bits.pdf and ../results/robustness/evidence_bits_jumps.csv
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

DELTA = 0.05
NEED = np.log2(1 / DELTA)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
FLOOR = -8.0


def main():
    T = pd.read_parquet("swebench_tidy.parquet")
    J = pd.read_csv("../results/cert_sota_jumps.csv")
    J = J[(J.bits == 0) & (J.board == "all") & (J.split == "verified")]
    Z = T[T.split == "verified"].groupby(["submission", "repo"]).resolved.mean().unstack()
    rows = []
    for _, r in J.iterrows():
        D = (Z.loc[r.new] - Z.loc[r.prev]).values.astype(float)
        with np.errstate(divide="ignore"):
            env = float(np.log2(1 + D).sum())
        task = 0.0 if r.n10 == 0 else float(-stats.binom.logsf(r.n10 - 1, r.n10 + r.n01, 0.5) / np.log(2))
        rows.append(dict(new=r.new, prev=r.prev, n10=r.n10, n01=r.n01, task_bits=task, env_bits=env))
    E = pd.DataFrame(rows)
    os.makedirs("../results/robustness", exist_ok=True)
    E.to_csv("../results/robustness/evidence_bits_jumps.csv", index=False)

    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    xmax = 26
    # thresholds
    for b, ls in [(0, "-"), (8, "--")]:
        ax.axvline(b + NEED, color=BLUE, lw=1.0, ls=ls, zorder=1)
        ax.axhline(b + NEED, color=ORANGE, lw=1.0, ls=ls, zorder=1)
    ax.axhspan(12, 15, color="#f2f2f2", zorder=0.5)
    ax.text(0.3, 13.9, "unreachable with 12 repositories (> 12 bits)", color=MUTED, fontsize=6, va="center")
    ax.text(NEED + 0.3, FLOOR + 0.6, "task $b{=}0$", color=INK, fontsize=6, rotation=90, va="bottom")
    ax.text(8 + NEED + 0.3, FLOOR + 0.6, "task $b{=}8$", color=INK, fontsize=6, rotation=90, va="bottom")
    ax.text(xmax - 0.3, NEED - 0.25, "repository $b{=}0$", color=INK, fontsize=6, ha="right", va="top")
    ax.text(xmax - 0.3, 8 + NEED - 0.25, "repository $b{=}8$", color=INK, fontsize=6, ha="right", va="top")
    y = np.maximum(E.env_bits.values, FLOOR)
    clipped = E.env_bits.values < FLOOR
    ax.scatter(E.task_bits[~clipped], y[~clipped], s=14, color=INK, edgecolor="white", lw=0.6, zorder=3)
    ax.scatter(E.task_bits[clipped], y[clipped], s=16, marker="v", color=INK, edgecolor="white", lw=0.6, zorder=3)
    ax.set_xlim(0, xmax); ax.set_ylim(FLOOR - 0.5, 15)
    ax.set_yticks([-8, -4, 0, 4, 8, 12])
    ax.set_xlabel("task-level evidence (bits)")
    ax.set_ylabel("repository-level evidence (bits)")
    ax.text(xmax - 0.3, FLOOR + 0.2, f"$\\blacktriangledown$ = below {FLOOR:.0f} bits", fontsize=6, ha="right", color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    out = "../../figures/fig_evidence_bits.pdf"
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print(E.describe().round(2).to_string())
    print("task-level >= 4.32:", int((E.task_bits >= NEED).sum()), " >= 12.32:", int((E.task_bits >= 8 + NEED).sum()),
          " repo max:", round(E.env_bits.max(), 2), " clipped:", int(clipped.sum()))


if __name__ == "__main__":
    main()
