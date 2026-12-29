"""Figure 1: the measurement problem on a real example (Gemma-2-9B, WVS 'death penalty'), plus the variance budget."""
from style import *
import matplotlib.gridspec as gs
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

d = json.load(open(os.path.join(HERE, "derived.json")))
P = h = None
for q, lam, pi, PP, hh in d["profiles_gemma2-9b"]:
    if q == "wvs287":
        P, h = np.array(PP), np.array(hh)
langs = ["en", "zh", "ja", "ko", "de", "ru", "es", "ar"]
ctry = ["USA", "CHN", "JPN", "KOR", "DEU", "RUS", "MEX", "EGY"]
lab = [f"{l} · {c}" for l, c in zip(langs, ctry)]
w = rjson("wvs_main.json")["forced_gemma2-9b"]

fig = plt.figure(figsize=(W2, 68 * MM))
G = gs.GridSpec(1, 4, figure=fig, width_ratios=[0.95, 1.4, 1.1, 0.75], wspace=0.6,
                left=0.06, right=0.975, bottom=0.19, top=0.86)

# ---- a: heatmap of language deviations under 6 templates ----
ax = fig.add_subplot(G[0, 0])
cmap = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#e58a99", "#b2203c"])
im = ax.imshow(P, cmap=cmap, norm=TwoSlopeNorm(0, -0.25, 0.25), aspect="auto")
ax.set_xticks(range(6)); ax.set_xticklabels([str(t + 1) for t in range(6)])
ax.set_yticks(range(8)); ax.set_yticklabels(lab, fontsize=5.6)
ax.set_xlabel("Prompt template")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.add_patch(Rectangle((-0.5, -0.5), 1, 8, fill=False, ec=NOISE, lw=1.3, zorder=5, clip_on=False))
tl0 = ax.get_xticklabels()[0]; tl0.set_color(NOISE); tl0.set_fontweight("bold")
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.2, aspect=18)
cb.set_ticks([-0.2, 0, 0.2]); cb.ax.tick_params(labelsize=5.4, length=1.5); cb.outline.set_visible(False)
cb.set_label("Deviation from cross-language mean", fontsize=5.6, labelpad=1.5)
ax.set_title("Same question, six wordings")

# ---- b: language profiles vs human country profile ----
ax = fig.add_subplot(G[0, 1])
x = np.arange(8)
hgrid(ax)
ax.axhline(0, color=AXIS, lw=0.5, zorder=1)
r1 = [np.corrcoef(P[:, t], h)[0, 1] for t in range(6)]
ra = np.corrcoef(P.mean(1), h)[0, 1]
for t in range(6):
    ax.plot(x, P[:, t], color=NOISE, lw=0.7, alpha=0.75, zorder=2, solid_capstyle="round")
ax.plot(x, P.mean(1), color=SIGNAL, lw=1.8, zorder=4, solid_capstyle="round")
ax.plot(x, h, ls="none", marker="D", ms=3.6, mfc=HUMAN, mec="white", mew=0.5, zorder=5)
ax.set_xticks(x); ax.set_xticklabels(langs)
ax.set_ylabel("Justifiability of the death penalty\n(deviation from mean, scale units)")
ax.set_ylim(-0.50, 0.42); ax.set_xlim(-0.4, 7.4)
ax.set_yticks([-0.2, 0, 0.2])
hd = [Line2D([], [], color=NOISE, lw=0.8), Line2D([], [], color=SIGNAL, lw=1.8),
      Line2D([], [], ls="none", marker="D", ms=3.6, mfc=HUMAN, mec="white")]
ax.legend(hd, ["single template", "average of six templates", "human respondents"],
          loc="lower left", fontsize=5.5, handlelength=1.6, borderaxespad=0.3)
ax.text(3.5, 0.415, "correlation with human profile\n" + f"single templates {min(r1):+.2f} to {max(r1):+.2f}".replace("-", "−") + "\n" +
        f"average of six {ra:+.2f}", ha="center", va="top", fontsize=5.5, color=INK2, linespacing=1.25)
ax.set_xlabel("Prompt language")
ax.set_title("Each wording tells a different story")

# ---- c: variance budget (all 61 WVS items) ----
ax = fig.add_subplot(G[0, 2])
la, pi, ev, kap = w["la"], w["pi"], w["ev"], w["kappa"]
rows = [("One template", la, pi, ev), ("Six templates", la, pi / 6, ev / 6), ("Stable language\neffect", la, 0, 0)]
y = np.arange(len(rows))[::-1]
for yi, (name, a, b, c) in zip(y, rows):
    ax.barh(yi, a / kap, color=SIGNAL, height=0.56, zorder=3)
    ax.barh(yi, b / kap, left=a / kap, color=NOISE, height=0.56, zorder=3, ec="white", lw=0.6)
    ax.barh(yi, c / kap, left=(a + b) / kap, color=SAMPLING, height=0.56, zorder=3, ec="white", lw=0.6)
    ax.text((a + b + c) / kap + 0.04, yi, f"{(a + b + c) / kap:.2f}", va="center", fontsize=5.8, color=INK)
ax.axvline(1, color=HUMAN, lw=0.7, zorder=4)
ax.text(1.03, y[0] + 0.42, "human\nbetween-country\nvariation", fontsize=5.4, va="bottom", ha="left", color=INK2, linespacing=1.05)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0, 1.75); ax.set_ylim(-1.75, 2.95)
ax.set_xlabel("Cross-language variance\n(relative to human between-country variance)")
hgrid(ax, "x")
hd = [Rectangle((0, 0), 1, 1, color=SIGNAL), Rectangle((0, 0), 1, 1, color=NOISE), Rectangle((0, 0), 1, 1, color=SAMPLING)]
lg = ax.legend(hd, ["language", "language × wording", "sampling"], loc="lower left", fontsize=5.4,
               handlelength=0.9, handleheight=0.9, bbox_to_anchor=(0.02, 0.0), frameon=True, framealpha=1,
               edgecolor="none", facecolor="white")
lg.set_zorder(6)
ax.set_title("Variation is inflated")

# ---- d: alignment ----
ax = fig.add_subplot(G[0, 3])
hgrid(ax)
r_each = w["r_obs_T1_each"]
jit = np.linspace(-0.13, 0.13, 6)
ax.scatter(np.zeros(6) + jit, r_each, s=9, color=NOISE, ec="white", lw=0.4, zorder=3)
ax.plot([-0.22, 0.22], [np.mean(r_each)] * 2, color=NOISE, lw=1.2, zorder=4)
ax.scatter([1], [w["r_obs_T"]], s=16, color=SIGNAL, ec="white", lw=0.4, zorder=3)
ax.errorbar([2], [w["r_corr"]], yerr=[[w["r_corr"] - w["ci"]["r_corr"][0]], [w["ci"]["r_corr"][1] - w["r_corr"]]],
            fmt="o", ms=4.2, color=SIGNAL_D, mec="white", mew=0.4, elinewidth=0.8, capsize=0, zorder=4)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1", "6", "6,\ncorrected"])
ax.set_xlabel("Templates\nper language")
ax.set_ylim(0, 0.47); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Alignment with human\ncountry differences (r)")
ax.set_title("Alignment is attenuated")

A = fig.axes  # heatmap, colorbar, b, c, d
finalize(fig, [(A[0], "a"), (A[2], "b"), (A[3], "c"), (A[4], "d")])
save(fig, "fig1")
