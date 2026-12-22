"""Per-run appendix table for study A5 from results/a5_runs.csv (written by analysis5.py).
Writes results/table_a5_runs.tex (rows only). Points = 100 x success difference.
Usage: python harness/tables5.py
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")


def pt(x, sign=True):
    v = 100 * x
    s = f"{v:+.1f}" if sign else f"{v:.1f}"
    return s.replace("-", "$-$")


def main():
    d = pd.read_csv(os.path.join(R, "a5_runs.csv"))
    order = {"7B": 0, "14B": 1, "32B": 2}
    d = d.sort_values(["agent", "seed"], key=lambda c: c.map(order) if c.name == "agent" else c)
    rows = []
    for _, r in d.iterrows():
        rows.append(" & ".join([
            r.agent, str(int(r.seed)), r.selected, pt(r.default_succ, False), pt(r.gain_env),
            f"{int(r.env_better)}/{int(r.env_worse)}", pt(r.L_env_bet_4), pt(r.L_env_kl_4), f"{r.ev_env_product:.1f}",
            f"{int(r.n10)}/{int(r.n01)}", pt(r.L_task_4), f"{r.text_bits:.0f}", pt(r.L_env_bet_text),
            pt(r.sealed_gain_env), pt(r.sealed_L_env_0), r.runner_up, pt(r.ru_gain_env), pt(r.ru_L_env_bet_8),
            f"{r.tokens_sel / 1e3:.0f}/{r.tokens_default / 1e3:.0f}",
        ]) + r" \\")
    head = [r"\begin{tabular}{@{}llcrrcrrrcrrrrrcrrc@{}}", r"\toprule",
            r"Agent & s & sel. & default & gain & $+/-$ & bet & kl & prod & $n_{10}/n_{01}$ & task & text & bet@text"
            r" & sealed & sealed $L$ & RU & gap & $L$@8 & tok \\", r"\midrule"]
    out = os.path.join(R, "table_a5_runs.tex")
    open(out, "w").write("\n".join(head + rows + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    print(open(out).read())

    # mixture e-value of the selected configuration over c00 (valid for heterogeneous tasks; Prop. heterotask (ii))
    from scipy import integrate
    import math
    mix = d[["agent", "seed", "n10", "n01"]].copy()
    mix["mixture_bits"] = [math.log2(integrate.quad(lambda l: (1 + l) ** a * (1 - l) ** b, 0, 1, limit=200)[0])
                           for a, b in zip(mix.n10, mix.n01)]
    mix["certified_4bits"] = mix.mixture_bits >= 4 + math.log2(20)
    mix.to_csv(os.path.join(R, "a5_mixture_bits.csv"), index=False)
    print(mix.to_string(index=False))

    # S6 table (results/a5_subsample.csv)
    sub = pd.read_csv(os.path.join(R, "a5_subsample.csv"))
    names = {"qwen7b": "7B", "qwen14b": "14B", "qwen32b": "32B"}
    ns = sorted(sub.n.unique())
    lines = [r"\begin{tabular}{@{}ll" + "r" * len(ns) + "@{}}", r"\toprule",
             r"Agent & & " + " & ".join(f"$n={n}$" for n in ns) + r" \\", r"\midrule"]
    for ag in ["qwen7b", "qwen14b", "qwen32b"]:
        g = sub[sub.agent == ag].groupby("n")
        if not len(sub[sub.agent == ag]):
            continue
        cert = g.L_env_bet.apply(lambda x: (x > 0).mean())
        lines.append(f"{names[ag]} & certified & " + " & ".join(f"{cert[n]:.2f}" for n in ns) + r" \\")
        lines.append(r" & gain & " + " & ".join(pt(g.gain_env.median()[n], False) for n in ns) + r" \\")
        lines.append(r" & $L_{\rm env}$ & " + " & ".join(pt(g.L_env_bet.median()[n]) for n in ns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = os.path.join(R, "table_a5_sub.tex")
    open(out, "w").write("\n".join(lines) + "\n")
    print(open(out).read())

    # exploratory fixed-N table (results/a5_explore_fixedN.csv), if present
    fp = os.path.join(R, "a5_explore_fixedN.csv")
    if os.path.exists(fp):
        F = pd.read_csv(fp)
        nf = sorted(F.n.unique())
        L = [r"\begin{tabular}{@{}ll" + "r" * len(nf) + "@{}}", r"\toprule",
             r"Agent & & " + " & ".join(f"{n}$\\times${72 // n}" for n in nf) + r" \\", r"\midrule"]
        for ag in ["qwen7b", "qwen14b", "qwen32b"]:
            g = F[F.agent == ag].groupby("n")
            if not len(F[F.agent == ag]):
                continue
            L.append(f"{names[ag]} & scene level & " + " & ".join(f"{g.env_certified.mean()[n]:.2f}" for n in nf) + r" \\")
            L.append(r" & task level & " + " & ".join(f"{g.task_certified.mean()[n]:.2f}" for n in nf) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        out = os.path.join(R, "table_a5_fixedN.tex")
        open(out, "w").write("\n".join(L) + "\n")
        print(open(out).read())


if __name__ == "__main__":
    main()
