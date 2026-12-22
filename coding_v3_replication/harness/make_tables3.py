"""LaTeX table for the v3 replication (pre-registered arms). python harness/make_tables3.py -> results/table_v3.tex"""
import pandas as pd, numpy as np, json
cert = pd.read_csv("results/certification_results_v3.csv")
fresh = pd.read_csv("results/fresh_validation_v3.csv")
NAME = {"repair": "repair", "resample": "resample"}
def cfg(h):
    m, t, r = h.split("_"); return f"{m}/{t}/{r[1:]}"
def pp(x, sign=True): return (f"{x*100:+.1f}" if sign else f"{x*100:.1f}").replace("-", "$-$")
rows = []
for run, g in cert.groupby("run", sort=False):
    a = {r.arm: r for r in g.itertuples()}
    a2, a7, a4, a5, a6 = a["2_struct_certaware"], a["7_arm2_config_LMprice"], a["4_free_empbest"], a["5_free_certaware"], a["6_holdout_struct_B"]
    fg = fresh[(fresh.run == run) & (fresh.arm == "2_struct_certaware") & (fresh.quantity == "gain")].fresh_estimate.iloc[0]
    L2 = pp(a2.L_mcnemar); L2 = f"\\textbf{{{L2}}}" if a2.L_mcnemar > 0 else L2
    rows.append(f"{a2.model} & {a2.seed} & {cfg(a2.hid)} & {pp(a2.gain)} & {a2.n10}/{a2.n01} & {L2} & {pp(a2.L_discpair)} & "
                f"{a7.bits:.0f}, {pp(a7.L_mcnemar)} & {a4.bits:.0f}, {pp(a4.gain)} & {pp(a5.L_mcnemar)} & {pp(a6.L_mcnemar)} & {pp(fg)} \\\\")
tex = r"""\begin{table*}[t]
\caption{Pre-registered coding replication (v3): $N=372$ search tasks per run, $\delta=0.05$, gains and bounds in percentage points
over the default (one call). Arm 2 selects, among $K=16$ structured configurations (mode/tests/extra attempts), the one with the
largest exact conditional McNemar lower bound $L$ at $b=4$ bits (primary certificate, bold when $L>0$); $L_{\rm dp}$ is the
discordant-pair bound (v2 primary). ``LM price'' certifies the same configuration and outcomes at its price as text under the
Qwen2.5-7B prior. Free text: best of 4 proposals by a hosted model (bits, empirical gain) and the certification-aware free-text
bound. Holdout: select on split A, certify on B ($N_B=181$) at 0 bits. Fresh: empirical gain of the arm-2 configuration on the 169
sealed tasks.}
\label{tab:v3}
\centering\small
\begin{tabular}{llllrrrrrrrr}
\toprule
Model & seed & arm 2 config & gain & $n_{10}/n_{01}$ & $L$ @4b & $L_{\rm dp}$ @4b & LM price (b, $L$) & best free text (b, gain) & free-text $L$ & holdout $L$ & fresh gain \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open("results/table_v3.tex", "w").write(tex)
print(tex)
