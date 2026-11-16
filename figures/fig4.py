"""Figure 4: the noise is each model's idiosyncratic response to each surface form, not translation error."""
from style import *
import matplotlib.gridspec as gs
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

d = json.load(open(os.path.join(HERE, "derived.json"), encoding="utf-8"))
M3 = ["qwen35-9b", "gemma2-9b", "llama31-8b"]

fig = plt.figure(figsize=(W2, 112 * MM))
G = gs.GridSpec(2, 3, figure=fig, width_ratios=[1.35, 0.85, 1.0], height_ratios=[1, 1.15], wspace=0.55, hspace=0.75,
                left=0.085, right=0.99, bottom=0.075, top=0.93)

# ---------- a: translation replicates ----------
ax = fig.add_subplot(G[0, 0])
dec = {"qwen35-9b": [19.3, 23.9, 3.1, 44.3, 9.5], "gemma2-9b": [15.8, 23.1, 4.8, 52.0, 4.3], "llama31-8b": [25.4, 32.3, 1.0, 32.0, 9.2]}
comp = ["language", "language × wording", "language × translator", "language × wording × translator", "sampling"]
ccol = [SIGNAL, NOISE, GOLD, NOISE_L, SAMPLING]
for i, k in enumerate(M3):
    left = 0
    for j, v in enumerate(dec[k]):
        ax.barh(i, v, left=left, color=ccol[j], height=0.62, ec="white", lw=0.6, zorder=3)
        if j == 2:
            ax.annotate(f"{v:.0f}%", xy=(left + v / 2, i - 0.31), xytext=(left + v / 2, i - 0.52), fontsize=5.4, ha="center",
                        va="bottom", color=GOLD, fontweight="bold", arrowprops=dict(arrowstyle="-", color=GOLD, lw=0.5))
        left += v
ax.set_yticks(range(3)); ax.set_yticklabels([MNAME[k] for k in M3])
ax.set_ylim(2.5, -0.9)
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0", "25", "50", "75", "100%"])
ax.set_xlabel("Share of single-template cross-language variance")
ax.tick_params(axis="y", length=0)
hd = [Rectangle((0, 0), 1, 1, color=c) for c in ccol]
ax.legend(hd, comp, loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=3, fontsize=5.3, handlelength=0.8,
          handleheight=0.8, columnspacing=0.8)
ax.set_title("Three wordings × three translators", fontsize=6.5, pad=6)

# ---------- b: what changes the profile more ----------
ax = fig.add_subplot(G[0, 1])
same_wording = {"qwen35-9b": 0.431, "gemma2-9b": 0.389, "llama31-8b": 0.578}
same_trans = {"qwen35-9b": 0.224, "gemma2-9b": 0.206, "llama31-8b": 0.264}
for i, k in enumerate(M3):
    ax.plot([0, 1], [same_wording[k], same_trans[k]], color=MCOL[k], lw=0.9, zorder=2)
    ax.plot([0, 1], [same_wording[k], same_trans[k]], "o", ms=3.6, color=MCOL[k], mec="white", mew=0.4, zorder=3)
    ax.text(1.08, same_trans[k] + (0.0 if k != "gemma2-9b" else -0.02) + (0.012 if k == "llama31-8b" else 0), MNAME[k],
            fontsize=5.3, color=MCOL[k], va="center")
ax.set_xticks([0, 1]); ax.set_xticklabels(["same wording,\nnew translator", "same translator,\nnew wording"], fontsize=5.6)
ax.set_xlim(-0.3, 1.9); ax.set_ylim(0, 0.7)
ax.set_ylabel("Correlation of language profiles")
hgrid(ax)
ax.set_title("Retranslation is a new draw", fontsize=6.5, pad=6)

# ---------- c: professional human translations ----------
ax = fig.add_subplot(G[0, 2])
cats = ["human\ntranslation", "machine,\noriginal wording", "machine,\nparaphrase"]
vals = {"qwen35-9b": [0.126, 0.190, 0.150], "gemma2-9b": [0.185, 0.193, 0.156], "llama31-8b": [0.361, 0.203, 0.325]}
for i, k in enumerate(M3):
    off = (i - 1) * 0.2
    ax.plot(np.arange(3) + off, vals[k], "o", ms=3.6, color=MCOL[k], mec="white", mew=0.4, zorder=3)
    for j in range(3):
        ax.plot([j + off] * 2, [0, vals[k][j]], color=MCOL[k], lw=0.6, alpha=0.5, zorder=2)
ax.set_xticks(range(3)); ax.set_xticklabels(cats, fontsize=5.4)
ax.set_ylim(0, 0.45); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Agreement with other\nmachine-translated templates")
hgrid(ax)
hd = [Line2D([], [], ls="none", marker="o", ms=3.6, color=MCOL[k]) for k in M3]
ax.legend(hd, [MNAME[k] for k in M3], fontsize=5.3, loc="upper right", borderaxespad=0.1)
ax.set_title("Professional translation is one more template", fontsize=6.5, pad=6)

# ---------- d: residual correlation between models ----------
ax = fig.add_subplot(G[1, 0:2])
models = d["resid_models"]; R = np.array(d["resid_corr"])
disp = {"qwen35-2b": "Qwen3.5-2B", "qwen35-4b": "Qwen3.5-4B", "qwen35-9b": "Qwen3.5-9B", "qwen25-7b": "Qwen2.5-7B",
        "qwen3-8b": "Qwen3-8B", "gemma3-4b": "Gemma-3-4B", "gemma2-9b": "Gemma-2-9B", "llama31-8b": "Llama-3.1-8B",
        "mistral-7b-v03": "Mistral-7B", "olmo2-7b-inst": "OLMo-2-7B", "phi35-mini": "Phi-3.5-mini"}
Rm = R.copy(); np.fill_diagonal(Rm, np.nan)
cmap = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f4f3ef", "#f3a07f", "#c4461a"])
mask = np.triu(np.ones_like(R, bool), 0)
Rp = np.where(mask, np.nan, R)
bot = gs.GridSpecFromSubplotSpec(1, 3, subplot_spec=G[1, :], width_ratios=[1.0, 0.85, 1.3], wspace=0.55)
ax.remove()
ax = fig.add_subplot(bot[2])
im = ax.imshow(Rp, cmap=cmap, norm=TwoSlopeNorm(0, -0.45, 0.45))
n = len(models)
for i in range(n):
    for j in range(i):
        ax.text(j, i, f"{R[i, j]:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center", fontsize=4.4,
                color=INK if abs(R[i, j]) < 0.5 else "white")
ax.set_xticks(range(n)); ax.set_xticklabels([disp[m] for m in models], rotation=55, ha="right", fontsize=5.2)
ax.set_yticks(range(n)); ax.set_yticklabels([disp[m] for m in models], fontsize=5.2)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlim(-0.5, n - 1.5); ax.set_ylim(n - 0.5, 0.5)
iu = np.tril_indices(n, -1)
ax.text(n - 1.7, 1.2, f"mean r = {R[iu].mean():.2f}", ha="right", va="center", fontsize=6, color=INK)
ax.set_title("Wording effects are not shared across models", fontsize=6.5, pad=6)

# ---------- e: interaction noise by language ----------
ax = fig.add_subplot(bot[0])
noise = {"qwen35-9b": dict(en=0.0130, zh=0.0117, ja=0.0120, ko=0.0105, de=0.0101, ru=0.0065, es=0.0080, ar=0.0116),
         "gemma2-9b": dict(en=0.0219, zh=0.0156, ja=0.0162, ko=0.0208, de=0.0108, ru=0.0192, es=0.0152, ar=0.0225),
         "llama31-8b": dict(en=0.0080, zh=0.0075, ja=0.0085, ko=0.0116, de=0.0066, ru=0.0068, es=0.0076, ar=0.0103)}
langs = ["en", "zh", "ja", "ko", "de", "ru", "es", "ar"]
ax.axvspan(-0.45, 0.45, color="#f1f0eb", zorder=0, lw=0)
for i, k in enumerate(M3):
    v = [noise[k][l] * 1000 for l in langs]
    ax.plot(range(8), v, color=MCOL[k], lw=0.8, zorder=2)
    ax.plot(range(8), v, "o", ms=3.2, color=MCOL[k], mec="white", mew=0.4, zorder=3)
ax.set_xticks(range(8)); ax.set_xticklabels(langs)
ax.set_xlim(-0.6, 7.6); ax.set_ylim(0, 25)
ax.set_xlabel("Prompt language")
ax.set_ylabel(r"Language × wording variance ($\times10^{-3}$)")
ax.text(0, 1.0, "never\ntranslated", ha="center", va="bottom", fontsize=5.3, color=INK2)
hgrid(ax)
hd = [Line2D([], [], color=MCOL[k], marker="o", ms=3, lw=0.8) for k in M3]
ax.legend(hd, [MNAME[k] for k in M3], fontsize=5.2, loc="lower right", ncol=1, borderaxespad=0.1)
ax.set_title("English is as noisy as translations", fontsize=6.5, pad=6)

# ---------- f: QC filter and fully equivalent items ----------
ax = fig.add_subplot(bot[1])
qc = {"qwen35-9b": (0.174, 0.165, 0.165), "gemma2-9b": (0.177, 0.181, 0.182), "llama31-8b": (0.317, 0.342, 0.344)}
labs = ["all cells", "translation-\nchecked cells", "fully equivalent\nparaphrases"]
for i, k in enumerate(M3):
    ax.plot(range(3), qc[k], color=MCOL[k], lw=0.9, zorder=2)
    ax.plot(range(3), qc[k], "o", ms=3.6, color=MCOL[k], mec="white", mew=0.4, zorder=3)
ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=5.4)
ax.set_ylim(0, 0.45); ax.set_xlim(-0.35, 2.35)
ax.set_ylabel("ρ(T = 1)")
hgrid(ax)
ax.set_title("Quality filtering does not help", fontsize=6.5, pad=6)

finalize(fig, list(zip(fig.axes, "abcfde")))
save(fig, "fig4")
