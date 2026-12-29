"""Write the SI Appendix tables (LaTeX) from the result files."""
import json, os
import numpy as np
from style import ROOT, WVS_ORDER, PEW_ORDER, cue_rows, rjson

OUT = os.path.join(ROOT, "figures", "out", "tables")
os.makedirs(OUT, exist_ok=True)
W = rjson("wvs_main.json"); Pw = rjson("pew_main.json")
AWQ = {"qwen25-32b", "qwen25-72b", "qwen3-32b", "llama31-70b"}


def f(x, d=2):
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def main_rows(src, order):
    rows = []
    for k, n in order:
        s = src["forced_" + k]
        null = s["ci"]["r_corr"][0] < 0 and s["r_corr"] < 0.1
        T80 = int(np.ceil(4 * (s["pi"] + s["ev"]) / s["la"]))
        name = n + ("$^{a}$" if k in AWQ else "")
        r_corr = f"{f(s['r_corr'])} [{f(s['ci']['r_corr'][0])}, {f(s['ci']['r_corr'][1])}]" + ("$^{b}$" if null else "")
        rows.append(f"{name} & {f(s['rho_T1'])} [{f(s['ci']['rho_T1'][0])}, {f(s['ci']['rho_T1'][1])}] & {f(s['rho_T6'])} & "
                    f"{f(s['H_obs_T1'])} & {f(s['H_true'])} [{f(s['ci']['H_true'][0])}, {f(s['ci']['H_true'][1])}] & "
                    f"{f(s['r_obs_T1_mean'], 3)} & {r_corr} & {T80} \\\\")
    return rows


head = (r"Model & $\rho_1$ [95\% CI] & $\rho_6$ & $V_1$ & $V^{*}$ [95\% CI] & $r_1$ & $r^{*}$ [95\% CI] & $T_{0.8}$ \\")
with open(os.path.join(OUT, "ed_table_wvs.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lccccccc}\n\\toprule\n" + head + "\n\\midrule\n")
    fh.write("\n".join(main_rows(W, [(k, n) for k, n, _, _ in WVS_ORDER])))
    fh.write("\n\\bottomrule\n\\end{tabular}\n")
with open(os.path.join(OUT, "ed_table_pew.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lccccccc}\n\\toprule\n" + head + "\n\\midrule\n")
    fh.write("\n".join(main_rows(Pw, PEW_ORDER)))
    fh.write("\n\\bottomrule\n\\end{tabular}\n")

# cue tables
for survey in ("wvs", "pew"):
    rows = cue_rows(survey)
    with open(os.path.join(OUT, f"ed_table_cue_{survey}.tex"), "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{lcccccc}\n\\toprule\n")
        fh.write(r"Model & Ratio, one template [95\% CI] & Ratio, corrected [95\% CI] & $P(\text{corrected}<1)$ & $\rho_1$ language / cue & $r^{*}$ language / cue \\" + "\n\\midrule\n")
        for r in rows:
            g = lambda k: float(r[k])
            fh.write(f"{r['model']} & {f(g('ratio_single_template'))} [{f(g('single_ci_lo'))}, {f(g('single_ci_hi'))}] & "
                     f"{f(g('ratio_corrected'))} [{f(g('corr_ci_lo'))}, {f(g('corr_ci_hi'))}] & {f(g('P_corrected_below_1'), 3)} & "
                     f"{f(g('rho_T1_language'))} / {f(g('rho_T1_country_cue'))} & {f(g('r_corr_language'))} / {f(g('r_corr_country_cue'))} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

# held-out templates and robustness checks for every open model
AM = rjson("all_models.json")
rows = ["\\multicolumn{13}{l}{\\textit{WVS}} \\\\"]
for s in ("wvs", "pew"):
    if s == "pew":
        rows.append("\\midrule\n\\multicolumn{13}{l}{\\textit{Pew}} \\\\")
    for k, n, _, _ in WVS_ORDER:
        v = AM[s]["models"].get(k)
        if v is None:
            continue
        rel = f"{f(v['rho_all'])} & {f(v['rho_qc'])}" if s == "wvs" else f"{f(v['rho1'])} & --"
        rows.append(f"{n} & {f(v['V_obs'])} & {f(v['V_pred'])} & {f(v['V_one'])} & {f(v['V_err_pred'])} / {f(v['V_err_one'])} & "
                    f"{f(v['r_obs'], 3)} & {f(v['r_pred'], 3)} & {f(v['r_one'], 3)} & {f(v['r_err_pred'], 3)} / {f(v['r_err_one'], 3)} & "
                    f"{rel} & {f(v['rho_full'])} & {round(8 * v['flips'])} \\\\")
with open(os.path.join(OUT, "si_table_all_models.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{l@{\\hskip 6pt}cccc@{\\hskip 8pt}cccc@{\\hskip 8pt}ccc@{\\hskip 8pt}c}\n\\toprule\n"
             " & \\multicolumn{4}{c}{Variation ratio on held-out templates} & \\multicolumn{4}{c}{Alignment on held-out templates} & "
             "\\multicolumn{3}{c}{$\\rho_1$} & Sign \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-12}\n"
             "Model & obs. & pred. & one & error & obs. & pred. & one & error & all & transl. & paraphr. & flips \\\\\n\\midrule\n"
             + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("tables written to", OUT)
