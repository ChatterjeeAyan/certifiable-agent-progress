"""LaTeX tables for v4. python harness/make_tables4.py -> results/table_v4.tex (appendix), results/table_v4_main.tex (body)"""
import json
import numpy as np, pandas as pd

cert = pd.read_csv("results/certification_results_v4.csv")
fresh = pd.read_csv("results/fresh_validation_v4.csv")
ORDER = {"Coder-7B": 0, "Coder-14B": 1, "Coder-32B": 2}


def cfg(h):
    m, t, r = h.split("_"); return f"{m}/{t}/{r[1:]}"


def pp(x, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "--"
    return (f"{x*100:+.1f}" if sign else f"{x*100:.1f}").replace("-", "$-$")


def bold(L):
    s = pp(L); return f"\\textbf{{{s}}}" if L > 0 else s


runs = sorted(cert.run.unique(), key=lambda r: (ORDER[cert[cert.run == r].model.iloc[0]], r))
full, main = [], []
for run in runs:
    g = cert[cert.run == run]; a = {r.arm: r for r in g.itertuples()}
    a1, a2, a4, a5, a6, a7, a9 = (a["1_default"], a["2_struct_certaware"], a["4_free_empbest"], a["5_free_certaware"],
                                  a["6_holdout_struct_B"], a["7_arm2_config_LMprice"], a["9_arm2_vs_computematched"])
    fr = fresh[(fresh.run == run) & (fresh.arm == "2_struct_certaware") & (fresh.quantity == "gain")]
    fg = fr.fresh_estimate.iloc[0] if len(fr) else np.nan
    fr9 = fresh[(fresh.run == run) & (fresh.arm == "9_arm2_vs_computematched") & (fresh.quantity == "gain")]
    fg9 = fr9.fresh_estimate.iloc[0] if len(fr9) else np.nan
    k = a9.baseline.split("_k")[-1]
    full.append(f"{a2.model} & {a2.seed} & {pp(a1.success, False)} & {cfg(a2.hid)} & {pp(a2.gain)} & {a2.n10}/{a2.n01} & {bold(a2.L_mcnemar)} & "
                f"{a7.bits:.0f}, {pp(a7.L_mcnemar)} & {a4.bits:.0f}, {pp(a4.gain)} & {pp(a5.L_mcnemar)} & {pp(a6.L_mcnemar)} & "
                f"{k}: {pp(a9.gain)}, {bold(a9.L_mcnemar)} & {pp(fg)} \\\\")
    main.append(f"{a2.model.replace('Coder-', '')}, {a2.seed} & {pp(a1.success, False)} & {pp(a2.gain)} & {a2.n10}/{a2.n01} & {bold(a2.L_mcnemar)} & "
                f"{pp(a7.L_mcnemar)} & {pp(a9.gain)} & {bold(a9.L_mcnemar)} & {pp(fg)} \\\\")
N = int(cert[cert.arm == "2_struct_certaware"].N.iloc[0])
tex = r"""\begin{table*}[!ht]
\caption{Pre-registered coding study v4 on fresh LiveCodeBench problems: $N=%d$ search tasks per run, $\delta=0.05$, success,
gains and bounds in percentage points. Arm 2 selects, among the same $K=16$ structured configurations as v3, the one with the
largest exact conditional McNemar lower bound $L$ at $b=4$ bits (primary certificate, bold when $L>0$). ``LM price'' certifies
the same configuration and outcomes at its price as text under the Qwen2.5-7B-Instruct prior. Free text: best of 4 proposals by
Qwen2.5-32B-Instruct (bits, empirical gain) and the certification-aware free-text bound. Holdout: select on split A, certify on B
at 0 bits. Compute-matched: gain of the arm-2 configuration over the default with $k^*$ samples and execution-based majority vote
($k^*$: gain, $L$ at 4 bits). Fresh: empirical gain over the default on the 105 sealed tasks.}
\label{tab:v4}
\centering\scriptsize\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{llrlrrrrrrrrr}
\toprule
Model & seed & default & arm 2 config & gain & $n_{10}/n_{01}$ & $L$ @4b & LM price (b, $L$) & best free text (b, gain) & free-text $L$ & holdout $L$ & compute-matched & fresh gain \\
\midrule
""" % N + "\n".join(full) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open("results/table_v4.tex", "w").write(tex)
tm = r"""\begin{table}[t]
\centering
\caption{Coding study v4 (fresh LiveCodeBench problems, $N=%d$ search tasks; points; $\delta=0.05$). Default: one-call success.
$L$: exact McNemar bound for the selected configuration over the default at 4 bits and at its text price; CM: gain and 4-bit bound
over the compute-matched default; fresh: gain on the 105 sealed tasks. Full table: \cref{tab:v4}.}
\label{tab:v4main}
\scriptsize\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Model, seed & default & gain & $n_{10}/n_{01}$ & $L$ @4b & $L$ @LM & CM gain & CM $L$ & fresh \\
\midrule
""" % N + "\n".join(main) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open("results/table_v4_main.tex", "w").write(tm)
print(tex); print(tm)
