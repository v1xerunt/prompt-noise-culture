"""Figure 6: published conclusions change; the field mostly uses the vulnerable design."""
from style import *
import csv
import matplotlib.gridspec as gs
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

Pw = rjson("pew_main.json"); NA = rjson("native_advantage.json")
cueW = list(csv.DictReader(open(os.path.join(MAT, "tables", "T3_language_vs_country_cue_wvs.csv"), encoding="utf-8")))
cueP = list(csv.DictReader(open(os.path.join(MAT, "tables", "T4_language_vs_country_cue_pew.csv"), encoding="utf-8")))
name_map = {"gemma-2-9b-it": "Gemma-2-9B", "gemma-3-4b-it": "Gemma-3-4B", "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
            "Mistral-7B-Instruct-v0.3": "Mistral-7B-v0.3", "OLMo-2-7B-Instruct": "OLMo-2-7B", "Phi-3.5-mini-instruct": "Phi-3.5-mini",
            "Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Qwen3-8B": "Qwen3-8B", "Qwen3.5-2B": "Qwen3.5-2B", "Qwen3.5-4B": "Qwen3.5-4B",
            "Qwen3.5-9B": "Qwen3.5-9B", "gemma-2-27b-it": "Gemma-2-27B", "Qwen2.5-32B-Instruct (AWQ)": "Qwen2.5-32B",
            "Qwen3-32B (AWQ)": "Qwen3-32B", "Qwen2.5-72B-Instruct (AWQ)": "Qwen2.5-72B", "Llama-3.1-70B-Instruct (AWQ)": "Llama-3.1-70B"}
order = [n for _, n, _, _ in WVS_ORDER]

fig = plt.figure(figsize=(W2, 118 * MM))
G = gs.GridSpec(2, 2, figure=fig, width_ratios=[1, 1.45], height_ratios=[1, 0.9], wspace=0.32, hspace=0.62,
                left=0.1, right=0.985, bottom=0.1, top=0.9)

# ---------- a: language cue vs country cue ----------
ax = fig.add_subplot(G[:, 0])
rows = sorted(cueW, key=lambda r: order.index(name_map[r["model"]]))
rows = [("WVS", r) for r in rows] + [("Pew", r) for r in cueP]
ypos, y, prev = [], 0, None
for g, _ in rows:
    if prev is not None and g != prev:
        y += 0.9
    ypos.append(y); prev = g; y += 1
ax.axvspan(0.15, 1, color="#eef3fb", zorder=0, lw=0)
ax.axvline(1, color=HUMAN, lw=0.6, zorder=1)
for yi, (g, r) in zip(ypos, rows):
    s1, sc = float(r["ratio_single_template"]), float(r["ratio_corrected"])
    lo, hi = float(r["corr_ci_lo"]), float(r["corr_ci_hi"])
    P = float(r["P_corrected_below_1"])
    flip = P > 0.95 and s1 > 1
    ax.plot([sc, s1], [yi, yi], color=AXIS, lw=0.5, zorder=1)
    ax.plot([lo, hi], [yi, yi], color=SIGNAL, lw=0.8, zorder=2)
    ax.plot(s1, yi, "o", ms=3.4, mfc="white", mec=NOISE, mew=1.0, zorder=3)
    ax.plot(sc, yi, "o", ms=3.6, color=SIGNAL, mec="white", mew=0.4, zorder=4)
labs = [name_map.get(r["model"], r["model"]) for _, r in rows]
ax.set_yticks(ypos); ax.set_yticklabels(labs, fontsize=5.6)
for tl, (g, r) in zip(ax.get_yticklabels(), rows):
    if float(r["P_corrected_below_1"]) > 0.95 and float(r["ratio_single_template"]) >= 1:
        tl.set_fontweight("bold"); tl.set_color(SIGNAL_D)
ax.set_xscale("log"); ax.set_xlim(0.15, 32)
ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"]); ax.minorticks_off()
ax.set_ylim(ypos[-1] + 0.8, -2.2)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Effect of prompt language relative to\nan explicit country cue (variance ratio)")
ax.text(0.17, -1.2, "country cue\nstronger", fontsize=5.4, color=SIGNAL_D, va="center")
ax.text(1.15, -1.2, "language\nstronger", fontsize=5.4, color=INK2, va="center")
for g in ("WVS", "Pew"):
    yy = np.array([yi for yi, (gg, _) in zip(ypos, rows) if gg == g])
    ax.annotate("", xy=(-0.42, yy[0] - 0.3), xytext=(-0.42, yy[-1] + 0.3), xycoords=("axes fraction", "data"),
                arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6), annotation_clip=False)
    ax.text(-0.44, yy.mean(), g, rotation=90, ha="right", va="center", fontsize=5.8, color=INK2, transform=ax.get_yaxis_transform())
hgrid(ax, "x")
hd = [Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=NOISE, mew=1.0),
      Line2D([], [], ls="none", marker="o", ms=3.6, color=SIGNAL)]
ax.legend(hd, ["one template", "corrected (95% CI)"], loc="lower right", fontsize=5.4, frameon=True, facecolor="white",
          edgecolor="none", framealpha=1)
ax.set_title("Does language move answers more than a country cue?")

# ---------- b: native-language advantage per template ----------
sub = gs.GridSpecFromSubplotSpec(1, 3, subplot_spec=G[0, 1], wspace=0.12)
langs = ["en", "zh", "ja", "ko", "de", "ru", "es", "ar"]
cmap = LinearSegmentedColormap.from_list("div", ["#c4461a", "#f3a07f", "#f4f3ef", "#86b6ef", "#1c5cab"])
for i, k in enumerate(["qwen35-9b", "gemma2-9b", "llama31-8b"]):
    a_ = fig.add_subplot(sub[i])
    A = np.array(NA["forced_" + k]["adv_t"]) * 100; avg = np.array(NA["forced_" + k]["adv_avg"]) * 100
    M = np.vstack([A, avg])
    a_.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -10, 10), aspect="auto")
    for t in range(6):
        for j in range(8):
            if np.sign(A[t, j]) != np.sign(avg[j]) and abs(avg[j]) > 1e-9:
                a_.add_patch(Rectangle((j - 0.5, t - 0.5), 1, 1, fill=False, ec=INK, lw=0.7))
    a_.axhline(5.5, color="white", lw=1.5)
    a_.set_xticks(range(8)); a_.set_xticklabels(langs, fontsize=5.2)
    a_.set_yticks(range(7)); a_.set_yticklabels([str(t + 1) for t in range(6)] + ["avg"] if i == 0 else [], fontsize=5.2)
    a_.tick_params(length=0)
    for s in a_.spines.values():
        s.set_visible(False)
    fl = float(NA["forced_" + k]["flips"])
    a_.set_title(f"{MNAME[k]}\n{fl * 100:.0f}% of languages flip", fontsize=5.8, pad=3, loc="center", fontweight="normal")
    if i == 0:
        a_.set_ylabel("Template", fontsize=6)
        bx = a_
from matplotlib.cm import ScalarMappable
cax = fig.add_axes([0.62, 0.535, 0.16, 0.010])
cbar = fig.colorbar(ScalarMappable(norm=TwoSlopeNorm(0, -10, 10), cmap=cmap), cax=cax, orientation="horizontal")
cbar.set_ticks([-10, 0, 10]); cbar.ax.tick_params(labelsize=5.2, length=1.5); cbar.outline.set_visible(False)
cbar.set_label("Native-language advantage (×100); boxed: sign opposite to the average", fontsize=5.4, labelpad=1.5)

# ---------- c: leaderboard instability (Pew) ----------
ax = fig.add_subplot(G[1, 1])
sub2 = gs.GridSpecFromSubplotSpec(1, 2, subplot_spec=G[1, 1], width_ratios=[0.8, 0.2], wspace=0.05)
ax.remove()
ax = fig.add_subplot(sub2[0])
mk = [k for k, _ in PEW_ORDER]
R = np.array([Pw["forced_" + k]["r_obs_T1_each"] + [Pw["forced_" + k]["r_corr"]] for k in mk])  # (5, 7)
ranks = (-R).argsort(0).argsort(0) + 1
pcol = {"qwen35-9b": VIOLET, "qwen3-8b": "#e87ba4", "qwen25-7b": MUTED, "gemma2-9b": AQUA, "llama31-8b": GOLD}
xs = list(range(6)) + [7]
for i, k in enumerate(mk):
    ax.plot(xs[:6], ranks[i, :6], color=pcol[k], lw=0.9, zorder=2)
    ax.plot([5, 7], [ranks[i, 5], ranks[i, 6]], color=pcol[k], lw=0.7, ls=(0, (1.5, 1.2)), zorder=2)
    ax.plot(xs, ranks[i], "o", ms=3.4, color=pcol[k], mec="white", mew=0.4, zorder=3)
    ax.text(7.4, ranks[i, 6], dict(PEW_ORDER)[k], fontsize=5.2, color=pcol[k], va="center")
ax.set_xticks(xs); ax.set_xticklabels(["1", "2", "3", "4", "5", "6", "cor."], fontsize=5.6)
ax.set_yticks(range(1, 6)); ax.set_ylim(5.5, 0.5); ax.set_xlim(-0.4, 7.3)
ax.set_xlabel("Template")
ax.set_ylabel("Alignment rank (Pew)")
ax.set_title("Which model is most aligned?  (τ = 0.07)", fontsize=6.5, pad=6)

A = fig.axes  # a, three heatmaps, colorbar, c
finalize(fig, [(A[0], "a", None, 15), (A[1], "b", "Does asking in the native language bring answers closer to that country?", 15),
               (A[5], "c")])
save(fig, "fig6")
