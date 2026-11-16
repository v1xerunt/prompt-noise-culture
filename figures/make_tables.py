"""Write Extended Data / Supplementary tables (LaTeX) from the result files."""
import csv, json, os, re
import numpy as np
from style import RES, MAT, ROOT, WVS_ORDER, PEW_ORDER, rjson, rtext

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
                    f"{f(s['r_obs_T1_mean'], 3)} & {r_corr} & " +
                    ("--" if null else f"{f(s['r_pred_ratio'])} / {f(s['r_emp_ratio'])}") + f" & {T80} \\\\")
    return rows


head = (r"Model & $\rho_1$ [95\% CI] & $\rho_6$ & $V_1$ & $V^{*}$ [95\% CI] & $r_1$ & $r^{*}$ [95\% CI] & gain pred./obs. & $T_{0.8}$ \\")
with open(os.path.join(OUT, "ed_table_wvs.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lcccccccc}\n\\toprule\n" + head + "\n\\midrule\n")
    fh.write("\n".join(main_rows(W, [(k, n) for k, n, _, _ in WVS_ORDER])))
    fh.write("\n\\bottomrule\n\\end{tabular}\n")
with open(os.path.join(OUT, "ed_table_pew.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lcccccccc}\n\\toprule\n" + head + "\n\\midrule\n")
    fh.write("\n".join(main_rows(Pw, PEW_ORDER)))
    fh.write("\n\\bottomrule\n\\end{tabular}\n")

# cue tables
name_map = {"gemma-2-9b-it": "Gemma-2-9B", "gemma-3-4b-it": "Gemma-3-4B", "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
            "Mistral-7B-Instruct-v0.3": "Mistral-7B-v0.3", "OLMo-2-7B-Instruct": "OLMo-2-7B", "Phi-3.5-mini-instruct": "Phi-3.5-mini",
            "Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Qwen3-8B": "Qwen3-8B", "Qwen3.5-2B": "Qwen3.5-2B", "Qwen3.5-4B": "Qwen3.5-4B",
            "Qwen3.5-9B": "Qwen3.5-9B", "gemma-2-27b-it": "Gemma-2-27B", "Qwen2.5-32B-Instruct (AWQ)": "Qwen2.5-32B",
            "Qwen3-32B (AWQ)": "Qwen3-32B", "Qwen2.5-72B-Instruct (AWQ)": "Qwen2.5-72B", "Llama-3.1-70B-Instruct (AWQ)": "Llama-3.1-70B"}
order = [n for _, n, _, _ in WVS_ORDER]
for fn, out in [("T3_language_vs_country_cue_wvs.csv", "ed_table_cue_wvs.tex"), ("T4_language_vs_country_cue_pew.csv", "ed_table_cue_pew.tex")]:
    rows = list(csv.DictReader(open(os.path.join(MAT, "tables", fn), encoding="utf-8")))
    rows.sort(key=lambda r: order.index(name_map[r["model"]]))
    with open(os.path.join(OUT, out), "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{lcccccc}\n\\toprule\n")
        fh.write(r"Model & Ratio, one template [95\% CI] & Ratio, corrected [95\% CI] & $P(\text{corrected}<1)$ & $\rho_1$ language / cue & $r^{*}$ language / cue \\" + "\n\\midrule\n")
        for r in rows:
            g = lambda k: float(r[k])
            fh.write(f"{name_map[r['model']]} & {f(g('ratio_single_template'))} [{f(g('single_ci_lo'))}, {f(g('single_ci_hi'))}] & "
                     f"{f(g('ratio_corrected'))} [{f(g('corr_ci_lo'))}, {f(g('corr_ci_hi'))}] & {f(g('P_corrected_below_1'), 3)} & "
                     f"{f(g('rho_T1_language'))} / {f(g('rho_T1_country_cue'))} & {f(g('r_corr_language'))} / {f(g('r_corr_country_cue'))} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
print("tables written to", OUT)
