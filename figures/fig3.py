"""Figure 3: one noise term, two opposite distortions."""
from style import *
import matplotlib.gridspec as gs
from matplotlib.lines import Line2D

W = rjson("wvs_main.json"); Pw = rjson("pew_main.json")

DS = rjson("dstudy.json")

fig = plt.figure(figsize=(W2, 136 * MM))
G = gs.GridSpec(2, 1, figure=fig, height_ratios=[1.45, 1], hspace=0.46, left=0.152, right=0.985, bottom=0.065, top=0.955)
top = gs.GridSpecFromSubplotSpec(1, 2, subplot_spec=G[0], wspace=0.08, width_ratios=[1, 1])
bot = gs.GridSpecFromSubplotSpec(1, 4, subplot_spec=G[1], wspace=0.62, width_ratios=[1, 1, 1, 1])

rows = []
for k, n, fam, p in WVS_ORDER:
    rows.append(("WVS", n, W["forced_" + k]))
for k, n in PEW_ORDER:
    rows.append(("Pew", n, Pw["forced_" + k]))
ypos, y, prev = [], 0, None
for r in rows:
    if prev is not None and r[0] != prev:
        y += 0.9
    ypos.append(y); prev = r[0]; y += 1
fr_y = [y + 0.9, y + 1.9]
ypos = np.array(ypos)

# ---------- a: homogenization ----------
ax = fig.add_subplot(top[0])
ax.axvspan(1, 6, color="#f7f6f2", zorder=0, lw=0)
ax.axvline(1, color=HUMAN, lw=0.7, zorder=1)
for yi, (g, n, s) in zip(ypos, rows):
    e = s["H_obs_T1_each"]
    ax.plot([min(e), max(e)], [yi, yi], color=NOISE_L, lw=2.2, solid_capstyle="round", zorder=2)
    ax.plot([s["H_true"], s["H_obs_T1"]], [yi, yi], color=AXIS, lw=0.5, zorder=1)
    ax.plot(s["H_obs_T1"], yi, "o", ms=3.4, mfc="white", mec=NOISE, mew=1.0, zorder=4)
    lo, hi = s["ci"]["H_true"]
    ax.plot([lo, hi], [yi, yi], color=SIGNAL, lw=0.8, zorder=3)
    ax.plot(s["H_true"], yi, "o", ms=3.4, color=SIGNAL, mec="white", mew=0.4, zorder=4)
for yi, (n, c) in zip(fr_y, CLOSED.items()):
    e = c["H1_each"]
    ax.plot([min(e), max(e)], [yi, yi], color=NOISE_L, lw=2.2, solid_capstyle="round", zorder=2)
    ax.plot(c["H1"], yi, "o", ms=3.4, mfc="white", mec=NOISE, mew=1.0, zorder=4)
    ax.plot(0.032, yi, "<", ms=3.6, color=SIGNAL, zorder=4, clip_on=False)
    ax.plot([0.032, c["H1"]], [yi, yi], color=AXIS, lw=0.5, zorder=1)
    ax.text(0.037, yi, "≈ 0", fontsize=5.2, color=SIGNAL, va="center", ha="left", zorder=5,
            bbox=dict(fc="white", ec="none", pad=0.3))
allY = list(ypos) + fr_y
labels = [r[1] for r in rows] + list(CLOSED)
ax.set_yticks(allY); ax.set_yticklabels(labels, fontsize=5.6)
ax.set_ylim(allY[-1] + 0.8, -2.3)
ax.set_xscale("log"); ax.set_xlim(0.03, 5.5)
ax.set_xticks([0.03, 0.1, 0.3, 1, 3]); ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3"]); ax.minorticks_off()
ax.set_xlabel("Cross-language variation relative to human between-country variation")
ax.tick_params(axis="y", length=0)
hgrid(ax, "x")
ax.text(1.06, -1.35, "more variable than\nhumans across countries", fontsize=5.4, color=INK2, va="center", linespacing=1.05)
for g, lab in [("WVS", "WVS"), ("Pew", "Pew")]:
    yy = ypos[[i for i, r in enumerate(rows) if r[0] == g]]
    ax.annotate("", xy=(-0.33, yy[0] - 0.3), xytext=(-0.33, yy[-1] + 0.3), xycoords=("axes fraction", "data"),
                arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6), annotation_clip=False)
    ax.text(-0.35, yy.mean(), lab, rotation=90, ha="right", va="center", fontsize=5.8, color=INK2, transform=ax.get_yaxis_transform())
ax.annotate("", xy=(-0.33, fr_y[0] - 0.3), xytext=(-0.33, fr_y[-1] + 0.3), xycoords=("axes fraction", "data"),
            arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6), annotation_clip=False)
ax.text(-0.35, np.mean(fr_y), "Proprietary", rotation=90, ha="right", va="center", fontsize=5.8, color=INK2, transform=ax.get_yaxis_transform())
hd = [Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=NOISE, mew=1.0),
      Line2D([], [], color=NOISE_L, lw=2.2), Line2D([], [], ls="none", marker="o", ms=3.4, color=SIGNAL)]
ax.legend(hd, ["one template (mean)", "range over six templates", "corrected (95% CI)"], loc="upper center",
          fontsize=5.4, bbox_to_anchor=(0.5, -0.115), ncol=3, columnspacing=1.2, frameon=False)
ax.set_title("Cultural variation is inflated", fontsize=6.5, pad=6)

# ---------- b: alignment ----------
ax = fig.add_subplot(top[1], sharey=ax)
ax.axvline(0, color=AXIS, lw=0.5)
for yi, (g, n, s) in zip(ypos, rows):
    lo, hi = s["ci"]["r_corr"]
    null = lo < 0 and s["r_corr"] < 0.1
    cs, cn = (MUTED, MUTED) if null else (SIGNAL, NOISE)
    e = s["r_obs_T1_each"]
    ax.plot([min(e), max(e)], [yi, yi], color="#e2e1dc" if null else NOISE_L, lw=2.2, solid_capstyle="round", zorder=2)
    ax.plot([s["r_obs_T1_mean"], s["r_corr"]], [yi, yi], color=AXIS, lw=0.5, zorder=1)
    ax.plot(s["r_obs_T1_mean"], yi, "o", ms=3.4, mfc="white", mec=cn, mew=1.0, zorder=4)
    ax.plot([lo, hi], [yi, yi], color=cs, lw=0.8, zorder=3)
    ax.plot(s["r_corr"], yi, "o", ms=3.4, color=cs, mec="white", mew=0.4, zorder=4)
ax.text(0.01, np.mean(fr_y), "not applicable,\nno language effect", fontsize=5.4, color=MUTED, va="center", ha="left")
ax.tick_params(axis="y", left=False, labelleft=False)
ax.spines["left"].set_visible(False)
ax.set_xlim(-0.17, 0.52)
ax.set_xlabel("Alignment with human country differences (r)")
hgrid(ax, "x")
ax.set_title("Cultural alignment is attenuated", fontsize=6.5, pad=6)

# ---------- c, d: theory vs observation as templates are added ----------
reps = [("qwen35-9b", VIOLET), ("gemma2-9b", AQUA), ("llama31-8b", MAGENTA)]
Tf = np.geomspace(1, 40, 200)
axH = fig.add_subplot(bot[0]); axR = fig.add_subplot(bot[1])
for k, c in reps:
    R = DS["forced_" + k]; s = W["forced_" + k]
    la, pi, ev, kap, rh = s["la"], s["pi"], s["ev"], s["kappa"], s["rho_H"]
    Ts = np.arange(1, 7)
    for ax, key, f, true in [(axH, "H", lambda T: (la + (pi + ev) / T) / kap, la / kap),
                             (axR, "r", lambda T: R["r_true"] * np.sqrt(la / (la + (pi + ev) / T) * rh), R["r_true"])]:
        m = [R["emp"][str(T)][key + "_mean"] for T in Ts]
        lo = [R["emp"][str(T)][key + "_min"] for T in Ts]; hi = [R["emp"][str(T)][key + "_max"] for T in Ts]
        ax.vlines(Ts, lo, hi, color=c, lw=0.7, alpha=0.6, zorder=2)
        ax.plot(Tf, f(Tf), color=c, lw=0.9, zorder=3)
        ax.plot(Ts, m, "o", ms=3.0, color=c, mec="white", mew=0.4, zorder=4)
        ax.axhline(true, color=c, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
for ax in (axH, axR):
    ax.set_xscale("log"); ax.set_xlim(0.9, 42); ax.set_xticks([1, 2, 4, 6, 10, 20, 40])
    ax.set_xticklabels(["1", "2", "4", "6", "10", "20", "40"]); ax.minorticks_off()
    ax.set_xlabel("Templates per language (T)")
    hgrid(ax)
axH.set_ylabel("Cross-language variation\n(relative to humans)")
axH.set_ylim(0, 1.85)
axR.set_ylabel("Alignment r")
axR.set_ylim(0, 0.36)
axH.set_title("Averaging lowers variation")
axR.set_title("Averaging raises alignment")
hd = [Line2D([], [], color=c, marker="o", ms=3, lw=0.9) for _, c in reps]
axH.legend(hd, [MNAME[k] for k, _ in reps], fontsize=5.3, loc="upper right", borderaxespad=0.0)
axR.text(40, 0.012, "dotted = corrected value", fontsize=5.2, color=INK2, ha="right")

# ---------- e, f: components from two templates predict the average of the four held-out templates ----------
AM = rjson("all_models.json")
NULL = {"qwen35-2b", "qwen3-8b", "gemma2-27b", "olmo2-7b-inst"}   # no detectable alignment on WVS
pairs = [(s, k, v) for s in ("wvs", "pew") for k, v in AM[s]["models"].items()]
for j, (key, lim, tick, lab) in enumerate([("V", (0.15, 5), [0.2, 0.5, 1, 2, 4], "variation ratio"), ("r", (0, 0.3), [0, 0.1, 0.2, 0.3], "alignment")]):
    ax = fig.add_subplot(bot[2 + j])
    use = pairs if key == "V" else [p for p in pairs if not (p[0] == "wvs" and p[1] in NULL)]
    o, p_, n_ = (np.array([v[f"{key}_{q}"] for _, _, v in use]) for q in ("obs", "pred", "one"))
    ax.plot(lim, lim, color=AXIS, lw=0.5, zorder=1)
    ax.scatter(o, n_, s=13, fc="white", ec=NOISE, lw=0.9, zorder=3)
    ax.scatter(o, p_, s=13, color=SIGNAL, ec="white", lw=0.4, zorder=4)
    if key == "V":
        ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(tick); ax.set_xticklabels([f"{t:g}" for t in tick]); ax.set_yticks(tick); ax.set_yticklabels([f"{t:g}" for t in tick]); ax.minorticks_off()
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Observed on four\nheld-out templates"); ax.set_ylabel(f"Estimated {lab}")
    hgrid(ax)
    if key == "V":
        ax.legend([Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=NOISE, mew=1.0), Line2D([], [], ls="none", marker="o", ms=3.4, color=SIGNAL)],
                  ["one template", "predicted"], loc="lower right", fontsize=5.4, borderaxespad=0.1)
    ax.set_title("Held-out variation" if key == "V" else "Held-out alignment", fontsize=6.5, pad=6)

finalize(fig, list(zip(fig.axes[:6], "abcdef")))
save(fig, "fig3")
