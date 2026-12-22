"""Deliverable figures. Run inside the python kernel after apply_figure_style() is available.
exec(open('harness/make_figures.py').read()) with X, C, sc, per, res, splits defined (see certify.py)."""
import math, numpy as np, matplotlib.pyplot as plt, matplotlib as mpl
import bounds as B

ORDER_COLORS = {"fixed": "#555555", "r1": "#4C72B0", "r2": "#DD8452"}
def grp(h):
    return "fixed" if h in ("h000_baseline", "h001_human") else ("r1" if h.endswith("_r1") else "r2")
LABEL = {"h000_baseline": "minimal baseline", "h001_human": "human-written"}

def fig_bits(per, X, C, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
    bgrid = np.linspace(0, max(per.bits.max() * 1.08, 450), 200)
    for ax, level, col_emp, col_lb, n in ((axes[0], "Task level", "task_success", "lb_task_llm", X.shape[1]),
                                          (axes[1], "Scene (cluster) level", "cluster_success", "lb_cluster_llm", C.shape[1])):
        M = X if level == "Task level" else C
        best = per.loc[per[col_emp].idxmax()]
        vbest = M.loc[best.scaffold_id].values
        ax.plot(bgrid, [B.occam_lower(vbest, 0.05, b) for b in bgrid], color="#999999", lw=1, ls="--", zorder=1)
        for _, r in per.iterrows():
            c = ORDER_COLORS[grp(r.scaffold_id)]
            ax.plot([r.bits, r.bits], [r[col_lb], r[col_emp]], color=c, lw=0.8, alpha=0.7, zorder=2)
            ax.scatter(r.bits, r[col_emp], s=22, color=c, zorder=3, edgecolor="white", lw=0.4)
            ax.scatter(r.bits, r[col_lb], s=22, facecolor="white", edgecolor=c, lw=1.0, zorder=3)
        b0 = per.set_index("scaffold_id").loc["h000_baseline", col_emp]
        ax.axhline(b0, color=ORDER_COLORS["fixed"], lw=0.7, ls=":", zorder=0)
        ax.set_title(f"{level} (n={n})", loc="left")
        ax.set_xlabel("description length b(h) under LLM prior (bits)")
        ax.margins(x=0.04)
    axes[0].set_ylabel("success rate")
    handles = [mpl.lines.Line2D([], [], marker="o", ls="", color=ORDER_COLORS[k], label=l) for k, l in
               (("fixed", "fixed in advance"), ("r1", "LLM proposals, round 1"), ("r2", "LLM proposals, round 2 (feedback)"))]
    handles += [mpl.lines.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#333333", label="95% Occam certificate"),
                mpl.lines.Line2D([], [], ls=":", color="#555555", label="minimal-baseline empirical success"),
                mpl.lines.Line2D([], [], ls="--", color="#999999", label="certificate of the best scaffold if it cost b bits")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=6.5)
    for ax in axes: ax.set_ylim(bottom=0)
    fig.savefig(path, dpi=300, bbox_inches="tight"); return fig

METHOD_LABEL = {
    "naive_no_correction": "Best scaffold, no selection penalty (invalid)",
    "uniform_prior_all_K(empirical-best)": "Uniform prior over all K (invalid: adaptive list)",
    "occam_llm_prior(empirical-best)": "LLM-likelihood prior, empirical best",
    "bound_minimizing(llm_prior)": "LLM-likelihood prior, bound-maximizing",
    "uniform_prior_round1(empirical-best)": "Uniform prior over pre-declared list",
    "sample_index_prior(bound-max)": "Sample-index prior (LLM sample stream)",
    "mixture_prior(bound-max)": "Mixture prior (LLM-likelihood + index)",
    "dev_search+uniform_K_on_rest": "Search on dev split, uniform-K on rest",
    "holdout_50_50": "50/50 holdout",
}
def fig_methods(res, path):
    meths = list(METHOD_LABEL)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, level in zip(axes, ("task", "cluster")):
        r = res[res.level == level].set_index("method")
        y = np.arange(len(meths))[::-1]
        for yi, m in zip(y, meths):
            if m not in r.index: continue
            row = r.loc[m]; invalid = not bool(row.valid)
            col = "#BBBBBB" if invalid else "#4C72B0"
            ax.plot([min(row.certified_gain, 0), row.certified_gain], [yi, yi], color=col, lw=1.2)
            ax.scatter(row.certified_gain, yi, s=26, facecolor=("white" if invalid else col), edgecolor=col, zorder=3)
            ax.scatter(row.emp_gain, yi, marker="|", s=60, color="#333333", zorder=4)
        ax.axvline(0, color="#333333", lw=0.6)
        ax.set_title(f"{'Task' if level=='task' else 'Scene (cluster)'} level", loc="left")
        ax.set_xlabel("gain over minimal baseline (success-rate points)")
        ax.margins(x=0.05)
    axes[0].set_yticks(np.arange(len(meths))[::-1]); axes[0].set_yticklabels([METHOD_LABEL[m] for m in meths])
    handles = [mpl.lines.Line2D([], [], marker="o", ls="", color="#4C72B0", label="95% certified gain (valid)"),
               mpl.lines.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#BBBBBB", label="not a valid certificate"),
               mpl.lines.Line2D([], [], marker="|", ls="", color="#333333", markersize=8, label="empirical gain of selected scaffold")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.6, -0.1), ncol=3, frameon=False, fontsize=6.5)
    fig.savefig(path, dpi=300, bbox_inches="tight"); return fig

def subsample_curves(X, C, sc_bits, splits, scene_of, n_grid, reps=200, seed=0, baseline="h000_baseline"):
    """Certified success of the selected scaffold vs number of scenes used (all tasks of a sampled scene set)."""
    rng = np.random.default_rng(seed)
    scenes = np.array(sorted(set(scene_of.values())))
    task_by_scene = {s: [t for t in X.columns if scene_of[t] == s] for s in scenes}
    out = []
    for n_sc in n_grid:
        acc = {k: [] for k in ("occam_bm", "holdout", "fixed_oracle", "uniform_r1", "empirical_best")}
        for _ in range(reps):
            S_ = rng.choice(scenes, n_sc, replace=False)
            cols = [t for s in S_ for t in task_by_scene[s]]
            M = X[cols]; N = len(cols); ph = M.mean(axis=1)
            lbs = {h: B.kl_inv_lower(ph[h], B.complexity(N, 0.05, sc_bits[h])) for h in M.index}
            acc["occam_bm"].append(max(lbs.values()))
            hb = ph.idxmax(); acc["empirical_best"].append(ph[hb])
            acc["fixed_oracle"].append(B.kl_inv_lower(ph[hb], B.complexity(N, 0.05, 0)))
            r1 = [h for h in M.index if not h.endswith("_r2")]
            h1 = ph[r1].idxmax(); acc["uniform_r1"].append(B.kl_inv_lower(ph[h1], B.complexity(N, 0.05, math.log2(len(r1)))))
            A = [t for t in cols if splits[t]["task_split"] == "A"]; Bc = [t for t in cols if splits[t]["task_split"] == "B"]
            hA = M[A].mean(axis=1).idxmax(); vB = M.loc[hA, Bc].values
            acc["holdout"].append(B.kl_inv_lower(vB.mean(), B.complexity(len(Bc), 0.05, 0)))
        out.append(dict(n_scenes=n_sc, n_tasks=n_sc * 3, **{k: float(np.mean(v)) for k, v in acc.items()},
                        **{k + "_sd": float(np.std(v)) for k, v in acc.items()}))
    import pandas as pd
    return pd.DataFrame(out)

def fig_curves(cur, path):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    spec = [("empirical_best", "empirical success of best scaffold (no guarantee)", "#BBBBBB", ":"),
            ("fixed_oracle", "certificate if it had been fixed in advance", "#888888", "--"),
            ("uniform_r1", "uniform prior over pre-declared list (8 scaffolds)", "#55A868", "-"),
            ("occam_bm", "LLM-prior Occam, bound-maximizing", "#4C72B0", "-"),
            ("holdout", "50/50 holdout", "#DD8452", "-")]
    for k, lab, c, ls in spec:
        ax.plot(cur.n_tasks, cur[k], color=c, ls=ls, marker="o", ms=2.5, lw=1.2, label=lab)
    ax.set_xlabel("tasks used (3 per sampled scene)"); ax.set_ylabel("task-level success / 95% certificate")
    ax.set_title("The LLM-likelihood prior stays near-vacuous at every budget", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.set_ylim(bottom=0); ax.margins(x=0.03)
    fig.savefig(path, dpi=300, bbox_inches="tight"); return fig
