"""Figure 5: option order is a second, hidden facet. Position biases that shift with language look like culture."""
from style import *
import matplotlib.gridspec as gs
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

M3 = ["qwen35-9b", "gemma2-9b", "llama31-8b"]
pb_pew = {"qwen35-9b": dict(en=-0.335, de=-0.397, fr=-0.339, ru=-0.339, es=-0.379, tr=-0.277, ja=-0.250, id=-0.352),
          "gemma2-9b": dict(en=-0.079, de=-0.040, fr=-0.071, ru=-0.094, es=-0.071, tr=-0.068, ja=-0.066, id=-0.076),
          "llama31-8b": dict(en=0.081, de=0.080, fr=0.032, ru=0.149, es=0.110, tr=0.090, ja=0.218, id=0.092)}
langs = ["en", "de", "fr", "ru", "es", "tr", "ja", "id"]

fig = plt.figure(figsize=(W2, 62 * MM))
G = gs.GridSpec(1, 4, figure=fig, width_ratios=[1.25, 0.85, 1.15, 0.95], wspace=0.62, left=0.07, right=0.985, bottom=0.29, top=0.86)

# ---------- a: position bias by language ----------
ax = fig.add_subplot(G[0])
ax.axhline(0, color=AXIS, lw=0.5)
for k in M3:
    v = [pb_pew[k][l] for l in langs]
    ax.plot(range(8), v, color=MCOL[k], lw=0.8, zorder=2)
    ax.plot(range(8), v, "o", ms=3.2, color=MCOL[k], mec="white", mew=0.4, zorder=3)
    ax.text(7.3, v[-1], MNAME[k], fontsize=5.3, color=MCOL[k], va="center")
ax.set_xticks(range(8)); ax.set_xticklabels(langs)
ax.set_xlim(-0.4, 9.6); ax.set_ylim(-0.45, 0.3)
ax.set_xlabel("Prompt language (Pew items)")
ax.set_ylabel("Shift toward the option listed first\n(scale units)")
ax.text(-0.2, 0.28, "primacy", fontsize=5.3, color=INK2, va="top")
ax.text(3.6, -0.44, "recency", fontsize=5.3, color=INK2, va="bottom")
hgrid(ax)
ax.set_title("Position bias changes with language", fontsize=6.5, pad=6)

# ---------- b: profile correlation same vs reversed order ----------
ax = fig.add_subplot(G[1])
same = {"Pew": [0.418, 0.514, 0.452], "WVS": [0.412, 0.517, 0.628]}
rev = {"Pew": [-0.080, 0.323, 0.041], "WVS": [0.114, 0.248, 0.194]}
for j, (srv, ls) in enumerate([("Pew", "-"), ("WVS", (0, (2, 1.2)))]):
    for i, k in enumerate(M3):
        ax.plot([0, 1], [same[srv][i], rev[srv][i]], color=MCOL[k], lw=0.9, ls=ls, alpha=1 if srv == "Pew" else 0.55, zorder=2)
        ax.plot([0, 1], [same[srv][i], rev[srv][i]], "o" if srv == "Pew" else "s", ms=3.2, color=MCOL[k],
                mec="white", mew=0.4, alpha=1 if srv == "Pew" else 0.6, zorder=3)
ax.axhline(0, color=AXIS, lw=0.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["same\norder", "reversed\norder"])
ax.set_xlim(-0.35, 1.35); ax.set_ylim(-0.15, 0.92); ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.set_ylabel("Agreement of language profiles\nbetween disjoint template sets")
hd = [Line2D([], [], color=INK2, marker="o", ms=3, lw=0.9), Line2D([], [], color=INK2, marker="s", ms=3, lw=0.9, ls=(0, (2, 1.2)), alpha=0.6)]
ax.legend(hd, ["Pew (142 items)", "WVS (28 items)"], fontsize=5.2, loc="upper right", borderaxespad=0.1)
hgrid(ax)
ax.set_title("Reversing the options", fontsize=6.5, pad=6)

# ---------- c: variance components with option order (Pew) ----------
ax = fig.add_subplot(G[2])
comp = {"qwen35-9b": [-3.6, 0.9, 24.8, 63.4, 14.5], "gemma2-9b": [15.6, 27.1, 7.6, 45.8, 3.9], "llama31-8b": [1.9, -6.5, 17.4, 71.7, 15.6]}
names = ["language", "lang. × wording", "lang. × order", "lang. × wording × order", "sampling"]
ccol = [SIGNAL, NOISE, VIOLET, NOISE_L, SAMPLING]
for i, k in enumerate(M3):
    v = np.clip(comp[k], 0, None); v = v / v.sum() * 100
    left = 0
    for j, x in enumerate(v):
        ax.barh(i, x, left=left, color=ccol[j], height=0.6, ec="white", lw=0.6, zorder=3)
        left += x
    if comp[k][0] < 3:
        ax.text(-1.5, i, "≈0", fontsize=5.2, color=SIGNAL, ha="right", va="center", fontweight="bold")
ax.set_yticks(range(3)); ax.set_yticklabels([MNAME[k] for k in M3])
ax.tick_params(axis="y", length=0, pad=10)
ax.set_ylim(2.5, -0.5); ax.set_xlim(0, 100)
ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0", "50", "100%"])
ax.set_xlabel("Share of single-prompt cross-language variance")
hd = [Rectangle((0, 0), 1, 1, color=c) for c in ccol]
ax.legend(hd, names, loc="upper center", bbox_to_anchor=(0.42, -0.27), ncol=3, fontsize=5.1, handlelength=0.8,
          handleheight=0.8, columnspacing=0.6)
ax.set_title("Little language signal survives", fontsize=6.5, pad=6)

# ---------- d: homogenization after each correction ----------
ax = fig.add_subplot(G[3])
H = {"qwen35-9b": [1.16, 0.25, -0.04], "gemma2-9b": [1.11, 0.26, 0.17], "llama31-8b": [0.91, 0.18, 0.02]}
for k in M3:
    v = H[k]
    ax.plot(range(3), v, color=MCOL[k], lw=0.9, zorder=2)
    ax.plot(range(3), v, "o", ms=3.4, color=MCOL[k], mec="white", mew=0.4, zorder=3)
ax.axhline(1, color=HUMAN, lw=0.6)
ax.axhline(0, color=AXIS, lw=0.5)
ax.text(2.3, 1.02, "humans", fontsize=5.3, color=INK2, ha="right", va="bottom")
ax.set_xticks(range(3)); ax.set_xticklabels(["one\nprompt", "wording\ncorrected", "+ order\ncorrected"], fontsize=5.6)
ax.set_xlim(-0.3, 2.35); ax.set_ylim(-0.1, 1.25)
ax.set_ylabel("Cross-language variation\n(relative to humans, Pew)")
hgrid(ax)
ax.set_title("Variation collapses", fontsize=6.5, pad=6)

finalize(fig, list(zip(fig.axes, "abcd")))
save(fig, "fig5")
