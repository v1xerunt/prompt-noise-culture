"""Figure 2: single-template measurements are unreliable; humans are not; scale does not help."""
from style import *
import matplotlib.gridspec as gs
from matplotlib.patches import Rectangle

W = rjson("wvs_main.json"); Pw = rjson("pew_main.json")
d = json.load(open(os.path.join(HERE, "derived.json")))
hum = human_cross()

fig = plt.figure(figsize=(W2, 104 * MM))
G = gs.GridSpec(2, 3, figure=fig, width_ratios=[1.55, 1.0, 1.0], height_ratios=[1, 1], wspace=0.42, hspace=0.62,
                left=0.138, right=0.985, bottom=0.08, top=0.925)

# ---------- a: rho(T=1) per model with CI + composition ----------
rows = []
for k, n, fam, p in WVS_ORDER:
    s = W["forced_" + k]
    rows.append(("WVS", n, s["rho_T1"], s["ci"]["rho_T1"], s["la"], s["pi"], s["ev"]))
for k, n in PEW_ORDER:
    s = Pw["forced_" + k]
    rows.append(("Pew", n, s["rho_T1"], s["ci"]["rho_T1"], s["la"], s["pi"], s["ev"]))
for n, c in CLOSED.items():
    rows.append(("Proprietary", n, c["rho"], c["rho_ci"], max(c["rho"], 0) * c["pi"], c["pi"], 0))

sub = gs.GridSpecFromSubplotSpec(1, 2, subplot_spec=G[:, 0], width_ratios=[1.6, 1.0], wspace=0.08)
ax = fig.add_subplot(sub[0, 0]); axc = fig.add_subplot(sub[0, 1], sharey=ax)
ypos, y, groups = [], 0, []
prev = None
for r in rows:
    if prev is not None and r[0] != prev:
        y += 0.9
    ypos.append(y); prev = r[0]; y += 1
ypos = np.array(ypos)
hv = np.array([v for _, _, _, v in hum])
q1, med, q3 = np.percentile(hv, [25, 50, 75])
ax.axvspan(q1, q3, color="#e9e8e2", zorder=0, lw=0)
ax.axvline(med, color=HUMAN, lw=0.7, zorder=1)
ax.text(med, -3.1, "humans,\ndifferent\ninstruments", ha="center", va="top", fontsize=5.2, color=INK2, linespacing=1.1, bbox=dict(fc="#e9e8e2", ec="none", pad=0.6))
for yi, r in zip(ypos, rows):
    col = INK2 if r[0] == "Proprietary" else SIGNAL
    ax.plot(r[3], [yi, yi], color=col, lw=0.8, solid_capstyle="round", zorder=2)
    ax.plot(r[2], yi, "o", ms=3.3, color=col, mec="white", mew=0.4, zorder=3)
ax.set_yticks(ypos); ax.set_yticklabels([r[1] for r in rows], fontsize=5.6)
ax.set_ylim(ypos[-1] + 0.8, -3.3)
ax.set_xlim(-0.1, 1.0); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
ax.axvline(0, color=AXIS, lw=0.5)
ax.set_xlabel("Single-template reliability ρ(T = 1)")
ax.tick_params(axis="y", length=0)
hgrid(ax, "x")
# group labels
for g, lab in [("WVS", "WVS, 61 items"), ("Pew", "Pew\n144 items"), ("Proprietary", "Proprietary")]:
    idx = [i for i, r in enumerate(rows) if r[0] == g]
    yy = ypos[idx]
    ax.annotate("", xy=(-0.6, yy[0] - 0.3), xytext=(-0.6, yy[-1] + 0.3), xycoords=("axes fraction", "data"),
                arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6), annotation_clip=False)
    ax.text(-0.64, yy.mean(), lab, rotation=90, ha="right", va="center", multialignment="center", fontsize=5.6, color=INK2, linespacing=1.0,
            transform=ax.get_yaxis_transform())
ax.set_title("Single-template language profiles are mostly noise")
# composition (share of single-template cross-language variance)
for yi, r in zip(ypos, rows):
    la, pi, ev = max(r[4], 0), max(r[5], 0), max(r[6], 0)
    tot = la + pi + ev
    if r[0] == "Proprietary":
        # one answer per prompt, so wording and sampling noise cannot be separated
        axc.barh(yi, 1, color=NOISE, height=0.7, zorder=3, hatch="//////", ec=SAMPLING, lw=0)
        continue
    axc.barh(yi, la / tot, color=SIGNAL, height=0.7, zorder=3)
    axc.barh(yi, pi / tot, left=la / tot, color=NOISE, height=0.7, zorder=3, ec="white", lw=0.4)
    axc.barh(yi, ev / tot, left=(la + pi) / tot, color=SAMPLING, height=0.7, zorder=3, ec="white", lw=0.4)
axc.set_xlim(0, 1); axc.set_xticks([0, 0.5, 1]); axc.set_xticklabels(["0", "50", "100%"])
axc.tick_params(axis="y", left=False, labelleft=False)
axc.spines["left"].set_visible(False)
axc.set_xlabel("Share of cross-\nlanguage variance")
hd = [Rectangle((0, 0), 1, 1, color=SIGNAL), Rectangle((0, 0), 1, 1, color=NOISE), Rectangle((0, 0), 1, 1, color=SAMPLING)]
axc.legend(hd, ["language", "lang. × wording", "sampling"], loc="upper left", bbox_to_anchor=(-0.02, 1.0),
           fontsize=5.2, handlelength=0.8, handleheight=0.8, ncol=1, borderaxespad=0.1, labelspacing=0.25)

# ---------- b: what rho ~ 0.18 looks like ----------
ax = fig.add_subplot(G[0, 1])
xs, ys = (np.array(v) for v in d["scatter_gemma2-9b"])
r = np.corrcoef(xs, ys)[0, 1]
ax.scatter(xs, ys, s=4, color=NOISE, alpha=0.45, lw=0, zorder=2)
lim = 0.42
ax.plot([-lim, lim], [-lim, lim], color=AXIS, lw=0.5, zorder=1)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4]); ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
ax.set_xlabel("Language deviation, template 1")
ax.set_ylabel("Language deviation, template 2")
ax.text(-0.39, 0.39, f"Gemma-2-9B\nr = {r:.2f}", va="top", fontsize=5.6, color=INK, zorder=4)
ax.set_title("Two equivalent wordings disagree", fontsize=6.5, pad=6)

# ---------- c: humans vs models ----------
ax = fig.add_subplot(G[1, 1])
open_rho = [W["forced_" + k]["rho_T1"] for k, *_ in WVS_ORDER] + [Pw["forced_" + k]["rho_T1"] for k, _ in PEW_ORDER]
fr = [c["rho"] for c in CLOSED.values()]
rng = np.random.default_rng(3)
same = [v for _, t, _, v in hum if t == "same statement"]
diff = [v for _, t, _, v in hum if t != "same statement"]
def strip(xc, vals, col, mk="o", s=10):
    jit = rng.uniform(-0.17, 0.17, len(vals))
    ax.scatter(xc + jit, vals, s=s, color=col, ec="white", lw=0.4, zorder=3, marker=mk)
    ax.plot([xc - 0.27, xc + 0.27], [np.median(vals)] * 2, color=INK, lw=1.0, zorder=4)
strip(0, same + diff, HUMAN)
strip(1, open_rho, SIGNAL)
strip(2, fr, INK2)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Humans", "Open\nLLMs", "Proprietary\nLLMs"], fontsize=5.8)
ax.set_ylim(-0.12, 1.0); ax.set_xlim(-0.5, 2.5)
ax.axhline(0, color=AXIS, lw=0.5)
ax.set_ylabel("Correlation of country (language)\nprofiles across instruments")
hgrid(ax)
ax.text(0.3, np.median(same + diff) + 0.02, f"{np.median(same + diff):.2f}", fontsize=5.6, va="bottom", color=INK)
ax.text(1.3, np.median(open_rho) + 0.02, f"{np.median(open_rho):.2f}", fontsize=5.6, va="bottom", color=INK)
ax.set_title("Human country differences are stable", fontsize=6.5, pad=6)

# ---------- d: scale does not help ----------
ax = fig.add_subplot(G[0, 2])
fams = {}
for k, n, fam, p in WVS_ORDER:
    fams.setdefault(fam, []).append((p, W["forced_" + k]["rho_T1"], W["forced_" + k]["ci"]["rho_T1"]))
LABPOS = {"Qwen3.5": (2.3, 0.065, "left"), "Qwen3": (37, 0.285, "left"), "Qwen2.5": (82, 0.211, "left"),
          "Gemma 2": (12.5, 0.29, "right"), "Llama 3.1": (80, 0.371, "left")}
fcol = {"Qwen2.5": VIOLET, "Llama 3.1": MAGENTA, "Qwen3": AQUA, "Qwen3.5": "#e87ba4", "Gemma 2": SIGNAL}
for fam, pts in fams.items():
    pts.sort()
    P_, R_ = [p for p, _, _ in pts], [v for _, v, _ in pts]
    c = fcol.get(fam, MUTED)
    if len(pts) > 1:
        ax.plot(P_, R_, color=c, lw=1.0, zorder=2)
        ax.scatter(P_, R_, s=11, color=c, ec="white", lw=0.4, zorder=3)
        lx, ly, ha = LABPOS[fam]
        ax.text(lx, ly, fam, fontsize=5.4, va="center", ha=ha, color=c)
    else:
        ax.scatter(P_, R_, s=9, color=MUTED, ec="white", lw=0.4, zorder=3)
ax.set_xscale("log"); ax.set_xlim(1.6, 250)
ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels(["2", "4", "8", "16", "32", "64"])
ax.minorticks_off()
ax.set_ylim(0, 0.5)
ax.set_xlabel("Parameters (billions)")
ax.set_ylabel("ρ(T = 1)")
hgrid(ax)
ax.set_title("Scale does not help", fontsize=6.5, pad=6)

# ---------- e: proprietary models, zero signal yet apparent variation ----------
ax = fig.add_subplot(G[1, 2])
names = list(CLOSED)
for i, n in enumerate(names):
    c = CLOSED[n]
    each = c["H1_each"]
    ax.scatter(np.full(6, i) + np.linspace(-0.12, 0.12, 6), each, s=9, color=NOISE, ec="white", lw=0.4, zorder=3)
    ax.plot([i - 0.2, i + 0.2], [c["H1"]] * 2, color=NOISE, lw=1.1, zorder=4)
    ax.errorbar(i + 0.38, c["Hc"], yerr=[[c["Hc"] - c["Hc_ci"][0]], [c["Hc_ci"][1] - c["Hc"]]], fmt="o", ms=3.6,
                color=SIGNAL_D, mec="white", mew=0.4, elinewidth=0.8, capsize=0, zorder=4)
ax.axhline(0, color=AXIS, lw=0.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(names, fontsize=5.8)
ax.set_xlim(-0.5, 1.75); ax.set_ylim(-0.05, 0.62)
ax.set_ylabel("Cross-language variation\n(relative to human countries)")
ax.text(1.38, 0.05, "corrected", fontsize=5.4, color=SIGNAL_D, ha="center", va="bottom")
ax.text(1.0, 0.585, "single templates", fontsize=5.4, color=NOISE, ha="center")
hgrid(ax)
ax.set_title("Variation without a language effect", fontsize=6.5, pad=6)

A = fig.axes  # a, a-composition, b, d (humans), c (scale), e
finalize(fig, [(A[0], "a"), (A[2], "b"), (A[4], "c"), (A[3], "d"), (A[5], "e")])
save(fig, "fig2")
