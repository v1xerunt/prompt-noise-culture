"""Figure 3: one noise term, two opposite biases, quantitatively predicted."""
from style import *
import matplotlib.gridspec as gs
from matplotlib.lines import Line2D

W = rjson("wvs_main.json"); Pw = rjson("pew_main.json")
DS = rjson("dstudy.json")

fig = plt.figure(figsize=(W2, 138 * MM))
G = gs.GridSpec(2, 1, figure=fig, height_ratios=[1.45, 1], hspace=0.38, left=0.095, right=0.99, bottom=0.07, top=0.95)
top = gs.GridSpecFromSubplotSpec(1, 2, subplot_spec=G[0], wspace=0.08, width_ratios=[1, 1])
bot = gs.GridSpecFromSubplotSpec(1, 4, subplot_spec=G[1], wspace=0.6, width_ratios=[1, 1, 1, 0.95])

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
ax.set_ylim(allY[-1] + 0.8, -1.6)
ax.set_xscale("log"); ax.set_xlim(0.03, 5.5)
ax.set_xticks([0.03, 0.1, 0.3, 1, 3]); ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3"]); ax.minorticks_off()
ax.set_xlabel("Cross-language variation relative to human between-country variation")
ax.tick_params(axis="y", length=0)
hgrid(ax, "x")
ax.text(1.08, -1.1, "more variable across languages\nthan humans across countries", fontsize=5.4, color=INK2, va="center")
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
ax.legend(hd, ["one template (mean)", "range over six templates", "corrected (95% CI)"], loc="lower right",
          fontsize=5.4, bbox_to_anchor=(1.0, 0.0), frameon=True, facecolor="white", edgecolor="none", framealpha=1)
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
ax.text(0.01, np.mean(fr_y), "not applicable:\nno language effect", fontsize=5.4, color=MUTED, va="center", ha="left")
ax.tick_params(axis="y", left=False, labelleft=False)
ax.spines["left"].set_visible(False)
ax.set_xlim(-0.17, 0.52)
ax.set_xlabel("Alignment with human country differences (r)")
hgrid(ax, "x")
ax.set_title("Cultural alignment is attenuated", fontsize=6.5, pad=6)

# ---------- c, d: theory vs observation as templates are added ----------
reps = [("qwen35-9b", VIOLET), ("gemma2-9b", AQUA), ("llama31-8b", GOLD)]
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
axH.set_title("Variation falls as predicted")
axR.set_title("Alignment rises as predicted")
hd = [Line2D([], [], color=c, marker="o", ms=3, lw=0.9) for _, c in reps]
axH.legend(hd, [MNAME[k] for k, _ in reps], fontsize=5.3, loc="upper right")
axR.text(40, 0.012, "dotted: corrected value", fontsize=5.2, color=INK2, ha="right")

# ---------- e: predicted vs observed r(6)/r(1) ----------
ax = fig.add_subplot(bot[2])
xs, ys, cols = [], [], []
for src, keys in [(W, [k for k, *_ in WVS_ORDER]), (Pw, [k for k, _ in PEW_ORDER])]:
    for k in keys:
        s = src["forced_" + k]
        if s["ci"]["r_corr"][0] < 0 and s["r_corr"] < 0.1:
            continue
        xs.append(s["r_pred_ratio"]); ys.append(s["r_emp_ratio"]); cols.append(SIGNAL if src is W else VIOLET)
ax.plot([1.3, 2.1], [1.3, 2.1], color=AXIS, lw=0.5, zorder=1)
ax.scatter(xs, ys, s=12, c=cols, ec="white", lw=0.4, zorder=3)
ax.set_xlim(1.35, 2.05); ax.set_ylim(1.35, 2.05)
ax.set_xticks([1.4, 1.6, 1.8, 2.0]); ax.set_yticks([1.4, 1.6, 1.8, 2.0])
ax.set_xlabel("Predicted gain, r(6) / r(1)")
ax.set_ylabel("Observed gain, r(6) / r(1)")
ax.text(1.38, 2.02, f"{len(xs)} models\nMAE = {np.mean(np.abs(np.array(xs) - np.array(ys))):.3f}", fontsize=5.4, va="top", color=INK2)
hd = [Line2D([], [], ls="none", marker="o", ms=3.4, color=SIGNAL), Line2D([], [], ls="none", marker="o", ms=3.4, color=VIOLET)]
ax.legend(hd, ["WVS", "Pew"], loc="lower right", fontsize=5.4)
hgrid(ax)
ax.set_title("Gain from averaging", fontsize=6.5, pad=6)

# ---------- f: held-out templates ----------
ax = fig.add_subplot(bot[3])
ho = [("Qwen3.5-9B", 0.011, 0.036), ("Gemma-2-9B", 0.049, 0.067), ("Llama-3.1-8B", 0.061, 0.065),
      ("Qwen2.5-72B", 0.035, 0.053), ("Llama-3.1-70B", 0.031, 0.050)]
for i, (n, f_, nv) in enumerate(ho):
    ax.plot([nv, f_], [i, i], color=AXIS, lw=0.6, zorder=1)
    ax.plot(nv, i, "o", ms=3.4, mfc="white", mec=NOISE, mew=1.0, zorder=3)
    ax.plot(f_, i, "o", ms=3.4, color=SIGNAL, mec="white", mew=0.4, zorder=3)
ax.set_yticks(range(len(ho))); ax.set_yticklabels([h[0] for h in ho], fontsize=5.6)
ax.set_ylim(len(ho) - 0.4, -1.3)
ax.set_xlim(0, 0.075); ax.set_xticks([0, 0.025, 0.05, 0.075]); ax.set_xticklabels(["0", ".025", ".05", ".075"])
ax.set_xlabel("Error on held-out templates")
ax.tick_params(axis="y", length=0)
hgrid(ax, "x")
ax.text(0.011, -0.85, "formula", color=SIGNAL, fontsize=5.4, ha="center")
ax.text(0.06, -0.85, "one-template r", color=NOISE, fontsize=5.4, ha="center")
ax.set_title("Out-of-sample test", fontsize=6.5, pad=6)

finalize(fig, list(zip(fig.axes[:6], "abcdef")))
save(fig, "fig3")
