"""SI Appendix figures: design guidance, post-training, human cross-instrument reliability, robustness."""
from style import *
import re
import matplotlib.gridspec as gs
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

W = rjson("wvs_main.json"); Pw = rjson("pew_main.json")

# =============== ED1: how many templates, and how to spend a budget ===============
fig = plt.figure(figsize=(W2, 80 * MM))
G = gs.GridSpec(1, 3, figure=fig, width_ratios=[1.1, 1, 1.15], wspace=0.5, left=0.11, right=0.99, bottom=0.15, top=0.9)
ax = fig.add_subplot(G[0])
rows = [(n, np.ceil(4 * (W["forced_" + k]["pi"] + W["forced_" + k]["ev"]) / W["forced_" + k]["la"])) for k, n, _, _ in WVS_ORDER]
rows += [(n + " (Pew)", np.ceil(4 * (Pw["forced_" + k]["pi"] + Pw["forced_" + k]["ev"]) / Pw["forced_" + k]["la"])) for k, n in PEW_ORDER]
y = np.arange(len(rows))
for yi, (n, T) in zip(y, rows):
    ax.plot([0, T], [yi, yi], color=SIGNAL, lw=1.6, solid_capstyle="round", zorder=2)
    ax.text(T + 0.8, yi, f"{T:.0f}", fontsize=5.0, va="center", color=INK2, zorder=4, bbox=dict(fc="white", ec="none", pad=0.3))
med = np.median([T for _, T in rows])
ax.axvline(med, color=HUMAN, lw=0.6)
ax.text(med + 0.5, -1.3, f"median {med:.0f}", fontsize=5.4, color=INK)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=5.2)
ax.set_ylim(len(rows) - 0.4, -1.8); ax.set_xlim(0, 45)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Templates per language for ρ = 0.8")
hgrid(ax, "x")
ax.set_title("How many templates are needed", fontsize=6.5, pad=6)

ax = fig.add_subplot(G[1])
Tf = np.arange(1, 41)
allr = np.array([[W["forced_" + k]["rho_T1"] * T / (1 + (T - 1) * W["forced_" + k]["rho_T1"]) for T in Tf] for k, *_ in WVS_ORDER])
ax.fill_between(Tf, allr.min(0), allr.max(0), color="#dfe9f8", lw=0, zorder=1)
for k in ["qwen35-9b", "gemma2-9b", "llama31-8b"]:
    r1 = W["forced_" + k]["rho_T1"]
    ax.plot(Tf, r1 * Tf / (1 + (Tf - 1) * r1), color=MCOL[k], lw=1.0, zorder=3, label=MNAME[k])
ax.axhline(0.8, color=HUMAN, lw=0.6)
ax.set_xlim(1, 40); ax.set_ylim(0, 1)
ax.set_xlabel("Templates per language (T)")
ax.set_ylabel("Reliability of language profile ρ(T)")
ax.legend(fontsize=5.3, loc="lower right")
ax.text(39, 0.82, "ρ = 0.8", fontsize=5.4, ha="right", va="bottom", color=INK)
hgrid(ax)
ax.set_title("Reliability grows with templates", fontsize=6.5, pad=6)

ax = fig.add_subplot(G[2])
bud = {}
cur = None
for line in rtext("budget.txt").splitlines():
    m = re.match(r"== forced_(\S+):", line)
    if m:
        cur = m.group(1); bud[cur] = {}; continue
    m = re.match(r"\s+T=(\d) x n=\s*(\d+) \(budget\s+(\d+)\): retest r = ([\d.]+)", line)
    if m and cur:
        bud[cur][(int(m.group(1)), int(m.group(2)))] = float(m.group(4))
alloc = [(1, 6), (2, 3), (3, 2), (1, 20)]
labs = ["1 × 6", "2 × 3", "3 × 2", "1 × 20"]
for k in ["qwen35-9b", "gemma2-9b", "llama31-8b"]:
    v = [bud[k][a] for a in alloc]
    ax.plot(range(3), v[:3], color=MCOL[k], lw=0.9, zorder=2)
    ax.plot(range(4), v, "o", ms=3.4, color=MCOL[k], mec="white", mew=0.4, zorder=3)
ax.axvspan(2.5, 3.5, color="#f1f0eb", lw=0, zorder=0)
ax.set_xticks(range(4)); ax.set_xticklabels(labs)
ax.set_xlabel("Templates × samples per cell")
ax.set_ylabel("Test–retest correlation of\nlanguage profiles")
ax.set_ylim(0, 0.4); ax.set_xlim(-0.4, 3.4)
ax.text(1.0, 0.39, "budget of 6 answers", fontsize=5.4, ha="center", va="top", color=INK2)
ax.text(3.0, 0.39, "budget\nof 20", fontsize=5.4, ha="center", va="top", color=INK2)
hgrid(ax)
ax.set_title("Spend the budget on wordings", fontsize=6.5, pad=6)
finalize(fig, list(zip(fig.axes, "abc")))
save(fig, "figS1")

# =============== ED2: post-training ===============
txt = rtext("base_vs_posttrained_raw.txt")
pt = {}
for line in txt.splitlines():
    m = re.match(r"(\S+)\s+61\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", line)
    if m:
        pt[m.group(1)] = dict(rho1=float(m.group(2)), H1=float(m.group(4)), Hc=float(m.group(5)))
groups = [("OLMo-2-7B", [("base", "olmo2-7b-base"), ("SFT", "olmo2-7b-sft"), ("DPO", "olmo2-7b-dpo"), ("instruct", "olmo2-7b-inst")]),
          ("Llama-3-8B", [("base", "llama3-8b-base"), ("instruct", "llama3-8b")]),
          ("Llama-3.1-8B", [("base", "llama31-8b-base"), ("instruct", "llama31-8b")]),
          ("Qwen3-4B", [("base", "qwen3-4b-base"), ("instruct", "qwen3-4b-inst2507")]),
          ("Qwen3-8B", [("base", "qwen3-8b-base"), ("instruct", "qwen3-8b")])]
fig = plt.figure(figsize=(W2 * 0.75, 100 * MM))
G = gs.GridSpec(2, 1, figure=fig, hspace=0.75, left=0.1, right=0.99, bottom=0.1, top=0.93)
ax = fig.add_subplot(G[0]); ax2 = fig.add_subplot(G[1])
x = 0; ticks, tl, sep = [], [], []
for gname, stages in groups:
    xs = []
    for st, key in stages:
        d = pt[key]
        ax.plot([x, x], [d["Hc"], d["H1"]], color=AXIS, lw=0.5, zorder=1)
        ax.plot(x, d["H1"], "o", ms=3.4, mfc="white", mec=NOISE, mew=1.0, zorder=3)
        ax.plot(x, d["Hc"], "o", ms=3.6, color=SIGNAL, mec="white", mew=0.4, zorder=3)
        ax2.plot(x, d["rho1"], "o", ms=3.6, color=SIGNAL, mec="white", mew=0.4, zorder=3)
        xs.append(x); ticks.append(x); tl.append(st); x += 1
    for a_ in (ax, ax2):
        a_.plot(xs, [pt[k]["Hc"] if a_ is ax else pt[k]["rho1"] for _, k in stages], color=SIGNAL, lw=0.7, zorder=2)
    ax.plot(xs, [pt[k]["H1"] for _, k in stages], color=NOISE, lw=0.7, zorder=2)
    for a_ in (ax, ax2):
        a_.text(np.mean(xs), -0.2, gname, transform=a_.get_xaxis_transform(), ha="center", va="top", fontsize=5.6, color=INK)
    sep.append(x - 0.5); x += 0.6
for a_ in (ax, ax2):
    a_.set_xticks(ticks); a_.set_xticklabels(tl, rotation=0, fontsize=5.0)
    for s_ in sep[:-1]:
        a_.axvline(s_ + 0.3, color=GRID, lw=0.6)
    hgrid(a_)
ax.set_ylabel("Cross-language variation\n(relative to humans)")
ax.set_ylim(0, 3.6)
hd = [Line2D([], [], color=NOISE, marker="o", ms=3.4, mfc="white", mew=1.0, lw=0.7), Line2D([], [], color=SIGNAL, marker="o", ms=3.4, lw=0.7)]
ax.legend(hd, ["one template", "corrected"], fontsize=5.4, loc="upper left")
ax.set_title("Single templates exaggerate the effect of post-training", fontsize=6.5, pad=6)
ax2.set_ylabel("ρ(T = 1)"); ax2.set_ylim(0, 0.45)
ax2.set_title("…and lowers reliability", fontsize=6.5, pad=6)
finalize(fig, list(zip(fig.axes, "ab")))
save(fig, "figS3")

# =============== ED3: human cross-instrument reliability ===============
hum = human_cross()
nice = {"men_jobs": "Men should have priority for scarce jobs", "univ_boy": "University more important for boys",
        "experts": "Experts should make decisions", "army": "Army rule", "strong_leader": "Strong leader without parliament",
        "democracy": "Democratic political system", "trust": "Most people can be trusted", "honest_elections": "Importance of honest elections",
        "homosex_moral": "Homosexuality (morally acceptable)", "homosex_accept": "Homosexuality (should be accepted)",
        "abortion": "Abortion", "divorce": "Divorce", "premarital_sex": "Sex before marriage",
        "men_leaders": "Men make better political leaders", "satisf_politics": "Satisfaction with political system"}
hum = sorted(hum, key=lambda r: (r[1] != "same statement", -r[3]))
fig = plt.figure(figsize=(W1 * 1.25, 70 * MM))
ax = fig.add_axes([0.5, 0.17, 0.47, 0.75])
k = sum(1 for h in hum if h[1] == "same statement")
y = np.array([i if i < k else i + 1.0 for i in range(len(hum))])
for yi, (c, t, n, r) in zip(y, hum):
    col = INK if t == "same statement" else INK2
    ax.plot([0, r], [yi, yi], color=col, lw=1.6, solid_capstyle="round")
    ax.text(r + 0.02, yi, f"{r:.2f} (n = {n})", fontsize=5.0, va="center", color=INK2)
ax.set_yticks(y); ax.set_yticklabels([nice[c] for c, *_ in hum], fontsize=5.4)
ax.set_ylim(y[-1] + 0.6, -1.4); ax.set_xlim(0, 1.25)
ax.axvspan(0.09, 0.37, color="#fbe0e4", lw=0, zorder=0)

ax.tick_params(axis="y", length=0)
ax.set_xlabel("Correlation of country means, WVS vs Pew")
ax.text(0.01, -1.0, "Same statement in both surveys", fontsize=5.6, ha="left", va="center", color=INK, fontweight="bold")
ax.text(0.01, k - 0.05, "Same construct, different question format", fontsize=5.6, ha="left", va="center", color=INK2, fontweight="bold")
hgrid(ax, "x")
save(fig, "figS2")
