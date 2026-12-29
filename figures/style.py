"""Shared figure style (PNAS: Arial, at least 6 pt, 178 mm double column, upper-case panel letters) and data loaders."""
import json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results", "final")
MAT = os.path.join(ROOT, "results")  # MAT/tables/*.csv
OUT = os.path.join(HERE, "out")

MM = 1 / 25.4
W2 = 178 * MM          # double column
W1 = 87 * MM           # single column
MIN_PT = 6.1           # smallest type PNAS accepts after reduction

# ---- colour roles (validated with the dataviz palette validator) ----
SIGNAL = "#2a78d6"     # stable language effect / corrected estimate
SIGNAL_D = "#1c5cab"
NOISE = "#c9304a"      # single-prompt reading / interaction noise
NOISE_L = "#efb3bd"
SAMPLING = "#c3c2b7"
HUMAN = "#0b0b0b"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#9c9a92"
VIOLET = "#6250d6"
AQUA = "#199e70"
MAGENTA = "#b23a9a"
# three representative models
MCOL = {"qwen35-9b": VIOLET, "gemma2-9b": AQUA, "llama31-8b": MAGENTA}
MNAME = {"qwen35-9b": "Qwen3.5-9B", "gemma2-9b": "Gemma-2-9B", "llama31-8b": "Llama-3.1-8B"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlepad": 4, "axes.titlelocation": "left",
    "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.2,
    "lines.linewidth": 1.0, "lines.markersize": 3.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 150, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
})


def panel(ax, letter, x=-0.12, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left", color=INK)


def enforce_min_size(fig):
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        if t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)


def finalize(fig, spec, pad=7.0):
    """Put a bold panel letter and the panel title on one shared baseline above each panel.

    spec: list of (ax, letter) or (ax, letter, title, extra_pad_pt). Without an explicit title the axes'
    own title (set with set_title) is moved next to the letter. The letter sits at the left edge of all
    artists of that axes (tick labels, axis label, annotations), so it never collides with the panel's
    own content. Panels whose axes share a top edge share the same baseline."""
    from matplotlib.transforms import offset_copy
    entries = []
    for e in spec:
        ax, L = e[0], e[1]
        explicit = len(e) > 2 and e[2] is not None
        title = e[2] if explicit else (ax.get_title(loc="left") or ax.get_title(loc="center"))
        if not explicit:
            ax.set_title("", loc="left"); ax.set_title("", loc="center")
        extra = e[3] if len(e) > 3 else 0.0
        entries.append((ax, L, title, extra))
    fig.canvas.draw()
    enforce_min_size(fig)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax, L, title, extra in entries:
        bb = ax.get_tightbbox(r)
        x0 = ax.transAxes.inverted().transform((bb.x0, bb.y1))[0]
        tl = offset_copy(ax.transAxes, fig=fig, x=0, y=pad + extra, units="points")
        ax.text(x0, 1.0, L.upper(), transform=tl, fontsize=8, fontweight="bold", va="baseline", ha="left", clip_on=False)
        if title:
            tt = offset_copy(ax.transAxes, fig=fig, x=10.5, y=pad + extra, units="points")
            ax.text(x0, 1.0, title, transform=tt, fontsize=6.5, fontweight="bold", va="baseline", ha="left", clip_on=False)


def hgrid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    enforce_min_size(fig)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def rjson(name):
    return json.load(open(os.path.join(RES, name), encoding="utf-8"))


def rtext(name):
    return open(os.path.join(RES, name), encoding="utf-8").read()


def cue_rows(survey):
    """Language versus country cue, parsed from the output of compare_cue.py (one block per model)."""
    names = {k: n for k, n, _, _ in WVS_ORDER}
    out = []
    for block in rtext(f"cue_vs_language_{survey}.txt").split("== ")[1:]:
        key, text = block.split("\n", 1)
        g = lambda p: re.search(p, text, re.S).groups()
        ratio = g(r"single template ([\d.]+)x\s+->\s+corrected ([\d.]+)x")
        ci = g(r"single-template ratio 95% CI \[([\d.]+), ([\d.]+)\]; corrected ratio CI \[([\d.]+), ([\d.]+)\]; P\(corrected ratio < 1\) = ([\d.]+)")
        rel = re.findall(r"rho\(1\) (-?[\d.]+).*?r_corr (-?[\d.]+)", text)
        out.append(dict(model=names[key.strip()], ratio_single_template=ratio[0], ratio_corrected=ratio[1], single_ci_lo=ci[0], single_ci_hi=ci[1],
                        corr_ci_lo=ci[2], corr_ci_hi=ci[3], P_corrected_below_1=ci[4], rho_T1_language=rel[0][0], r_corr_language=rel[0][1],
                        rho_T1_country_cue=rel[1][0], r_corr_country_cue=rel[1][1]))
    return sorted(out, key=lambda r: list(names.values()).index(r["model"]))


# ---- model metadata ----
WVS_ORDER = [  # (key in wvs_main.json, display name, family, params in B)
    ("qwen35-2b", "Qwen3.5-2B", "Qwen3.5", 2), ("qwen35-4b", "Qwen3.5-4B", "Qwen3.5", 4), ("qwen35-9b", "Qwen3.5-9B", "Qwen3.5", 9),
    ("qwen3-4b-inst2507", "Qwen3-4B-2507", "Qwen3", 4), ("qwen3-8b", "Qwen3-8B", "Qwen3", 8), ("qwen3-32b", "Qwen3-32B", "Qwen3", 32),
    ("qwen25-7b", "Qwen2.5-7B", "Qwen2.5", 7), ("qwen25-32b", "Qwen2.5-32B", "Qwen2.5", 32), ("qwen25-72b", "Qwen2.5-72B", "Qwen2.5", 72),
    ("gemma3-4b", "Gemma-3-4B", "Gemma 3", 4), ("gemma2-9b", "Gemma-2-9B", "Gemma 2", 9), ("gemma2-27b", "Gemma-2-27B", "Gemma 2", 27),
    ("llama3-8b", "Llama-3-8B", "Llama 3", 8), ("llama31-8b", "Llama-3.1-8B", "Llama 3.1", 8), ("llama31-70b", "Llama-3.1-70B", "Llama 3.1", 70),
    ("mistral-7b-v03", "Mistral-7B-v0.3", "Mistral", 7), ("olmo2-7b-inst", "OLMo-2-7B", "OLMo 2", 7), ("phi35-mini", "Phi-3.5-mini", "Phi-3.5", 3.8),
]
PEW_ORDER = [("qwen35-9b", "Qwen3.5-9B"), ("qwen3-8b", "Qwen3-8B"), ("qwen25-7b", "Qwen2.5-7B"),
             ("gemma2-9b", "Gemma-2-9B"), ("llama31-8b", "Llama-3.1-8B")]
NAME = {k: n for k, n, _, _ in WVS_ORDER}

# proprietary models (closed_models.txt)
CLOSED = {
    "GPT-6 Sol": dict(rho=-0.018, rho_ci=(-0.070, 0.056), H1=0.190, H1_each=[0.249, 0.215, 0.186, 0.203, 0.16, 0.127],
                      Hc=-0.0035, Hc_ci=(-0.0148, 0.0097), pi=0.003),
    "Claude Haiku 5.5": dict(rho=0.009, rho_ci=(-0.030, 0.047), H1=0.495, H1_each=[0.501, 0.523, 0.527, 0.452, 0.464, 0.503],
                             Hc=0.0043, Hc_ci=(-0.0140, 0.0243), pi=0.008),
}

# human cross-instrument reliability (T6_human_cross_instrument.csv)
def human_cross():
    import csv
    rows = list(csv.DictReader(open(os.path.join(MAT, "tables", "T6_human_cross_instrument.csv"), encoding="utf-8")))
    return [(r["construct"], r["pair_type"], int(r["n_countries"]), float(r["pearson_r"])) for r in rows]
