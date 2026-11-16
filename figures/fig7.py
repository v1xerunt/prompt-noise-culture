"""Figure 7: low-resource languages. Denoising reveals large, stable deviations that are not culture specific."""
from style import *
import re
import matplotlib.gridspec as gs
from matplotlib.lines import Line2D

WD = rjson("wide24.json")
RESC = {"en": 5, "zh": 5, "ja": 5, "de": 5, "es": 5, "ar": 5, "ko": 4, "ru": 4, "pt": 4, "tr": 4, "fa": 4, "vi": 4,
        "id": 3, "th": 3, "el": 3, "uk": 3, "bn": 3, "ur": 3, "tl": 3, "kk": 3, "sw": 2, "am": 2, "my": 1, "mn": 1}
M3 = ["qwen35-9b", "gemma2-9b", "llama31-8b"]
LOW = ["sw", "am", "my", "mn"]

# translators3.txt: stable deviation (x1000) under Qwen (Q), Gemma (G), NLLB (N) translation; own-country r
t3 = {}
cur = None
for line in rtext("translators3.txt").splitlines():
    m = re.match(r"== (\S+):", line)
    if m:
        cur = m.group(1); t3[cur] = {}; continue
    m = re.match(r"\s+([a-z]{2})\s+(\d)\s+\|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\|", line)
    if m and cur:
        t3[cur][m.group(1)] = tuple(float(m.group(i)) for i in (3, 4, 5))
# specificity.txt
spec = {}
for line in rtext("specificity.txt").splitlines():
    m = re.match(r"== (\S+) \[(\w+)-translated\].*own-country r ([\d.]+), other-country r ([\d.]+).*mean ([\d.]+)", line)
    if m:
        spec[(m.group(1), m.group(2))] = (float(m.group(3)), float(m.group(4)), float(m.group(5)))
# deviation_style.txt: mean shift per language
shift = {}
cur = None
for line in rtext("deviation_style.txt").splitlines():
    m = re.match(r"== (\S+)\s+\(x1000\)\s+lang.*", line)
    if m:
        cur = m.group(1); shift[cur] = {}; continue
    m = re.match(r"\s+([a-z]{2})\s+(\d)\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+([+-][\d.]+)", line)
    if m and cur:
        shift[cur][m.group(1)] = float(m.group(3))

fig = plt.figure(figsize=(W2, 58 * MM))
G = gs.GridSpec(1, 4, figure=fig, width_ratios=[1.15, 1.0, 0.95, 1.2], wspace=0.55, left=0.06, right=0.99, bottom=0.2, top=0.86)

# ---------- a: stable deviation by resource class ----------
ax = fig.add_subplot(G[0])
rng = np.random.default_rng(1)
for j, k in enumerate(M3):
    W = WD["wide_" + k]
    for l, v in zip(W["langs"], W["true"]):
        x = RESC[l] + (j - 1) * 0.18 + rng.uniform(-0.05, 0.05)
        ax.plot(x, max(v, 1e-4) * 1000, "o", ms=3.0, color=MCOL[k], mec="white", mew=0.3, alpha=0.95, zorder=3)
for c in range(1, 6):
    vals = [WD["wide_" + k]["true"][i] * 1000 for k in M3 for i, l in enumerate(WD["wide_" + k]["langs"]) if RESC[l] == c]
    ax.plot([c - 0.33, c + 0.33], [np.median(vals)] * 2, color=INK, lw=1.0, zorder=4)
ax.set_yscale("log"); ax.set_ylim(0.7, 60)
ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(["1", "3", "10", "30"]); ax.minorticks_off()
ax.set_xlim(5.5, 0.5); ax.set_xticks([5, 4, 3, 2, 1]); ax.set_xticklabels(["5\nhigh", "4", "3", "2", "1\nlow"])
ax.set_xlabel("Language resource class")
ax.set_ylabel(r"Stable language deviation ($\times10^{-3}$)")
hgrid(ax)
hd = [Line2D([], [], ls="none", marker="o", ms=3.2, color=MCOL[k]) for k in M3]
ax.legend(hd, [MNAME[k] for k in M3], fontsize=5.2, loc="upper left", borderaxespad=0.1)
ax.set_title("Larger, and not noise", fontsize=6.5, pad=6)

# ---------- b: LLM translation vs dedicated MT ----------
ax = fig.add_subplot(G[1])
for k in M3:
    for l, (q, g, n) in t3[k].items():
        lo = l in LOW
        ax.plot(q, n, "o", ms=3.4 if lo else 2.8, color=MCOL[k], mec="white", mew=0.3, alpha=1 if lo else 0.7, zorder=3)
        if lo and k == "llama31-8b":
            pass
ax.plot([0.8, 80], [0.8, 80], color=AXIS, lw=0.5, zorder=1)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.8, 80); ax.set_ylim(0.8, 80)
ax.set_xticks([1, 3, 10, 30]); ax.set_xticklabels(["1", "3", "10", "30"])
ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(["1", "3", "10", "30"]); ax.minorticks_off()
ax.set_xlabel("Stable deviation, LLM translation")
ax.set_ylabel("Stable deviation, NLLB-200")
ax.text(1.0, 60, "16 languages\n× 3 models", fontsize=5.4, color=INK2, va="top")
hgrid(ax)
ax.set_title("Not a translation artefact", fontsize=6.5, pad=6)

# ---------- c: own country vs other countries ----------
ax = fig.add_subplot(G[2])
for j, k in enumerate(M3):
    for i, tr in enumerate(["Qwen", "NLLB"]):
        own, oth, rank = spec[(k, tr)]
        x = j + (i - 0.5) * 0.32
        ax.plot([x, x], [oth, own], color=MCOL[k], lw=0.8, zorder=2)
        ax.plot(x, oth, "o", ms=3.4, mfc="white", mec=MCOL[k], mew=0.9, zorder=3)
        ax.plot(x, own, "o", ms=3.6, color=MCOL[k], mec="white", mew=0.4, zorder=3)
ax.set_xticks(range(3)); ax.set_xticklabels([MNAME[k].replace("-", "-\n", 1) for k in M3], fontsize=5.5)
ax.set_ylim(0, 0.45); ax.set_xlim(-0.55, 2.55)
ax.set_ylabel("Correlation of model deviation\nwith human deviation")
hd = [Line2D([], [], ls="none", marker="o", ms=3.4, color=INK2), Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=INK2)]
ax.legend(hd, ["own country", "other 15 countries"], fontsize=5.2, loc="upper right", borderaxespad=0.1)
hgrid(ax)
ax.set_title("Not the local culture", fontsize=6.5, pad=6)

# ---------- d: uniform response shift (Llama) ----------
ax = fig.add_subplot(G[3])
langs = sorted(shift["llama31-8b"], key=lambda l: (-RESC[l], l))
x = np.arange(len(langs))
ax.axhline(0, color=AXIS, lw=0.5)
for k in M3:
    v = [shift[k][l] for l in langs]
    ax.plot(x, v, "o", ms=2.8, color=MCOL[k], mec="white", mew=0.3, zorder=3, alpha=1 if k == "llama31-8b" else 0.6)
    if k == "llama31-8b":
        ax.plot(x, v, color=MCOL[k], lw=0.6, zorder=2)
ax.axvspan(x[-4] - 0.5, x[-1] + 0.5, color="#f1f0eb", zorder=0, lw=0)
ax.set_xticks(x); ax.set_xticklabels(langs, fontsize=4.9, rotation=90)
ax.set_xlim(-0.6, len(langs) - 0.4); ax.set_ylim(-0.2, 0.16)
ax.set_ylabel("Mean shift along the scale\n(scale units)")
ax.text(x[-3] + 0.5, 0.155, "low-\nresource", fontsize=5.3, color=INK2, ha="center", va="top")
hgrid(ax)
ax.set_title("A uniform shift in one model", fontsize=6.5, pad=6)

finalize(fig, list(zip(fig.axes, "abcd")))
save(fig, "fig7")
