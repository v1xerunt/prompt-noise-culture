"""All models. Table of rho(1), homogenization (single template -> corrected), alignment r (single template -> corrected),
and leaderboard stability: rank models by r_obs under each single template; Kendall tau between templates and with
the corrected ranking. Usage: python e1_table.py [--prefix forced_] [--out results/e1.json]"""
import argparse, glob, json, os, sys, itertools
import numpy as np
from scipy.stats import kendalltau
sys.path.insert(0, os.path.dirname(__file__))
from common import D, G, LANGS, read_jsonl
from analyze import human_tables, cells, summarize

ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default="forced_"); ap.add_argument("--out", default=None)
a = ap.parse_args()
items = read_jsonl(D + "/items.jsonl"); langs = list(LANGS); H, Hv = human_tables(items, langs)
PRE = ("cue_forced_", "cue_", "rep_forced_", "rep_", "wideg_forced_", "widen_forced_", "wide_", "raw_forced_", "rev_forced_", "patch_", "forced_")
files = sorted(f[:-3] if f.endswith(".gz") else f for f in glob.glob(f"{G}/{a.prefix}*.jsonl") + glob.glob(f"{G}/{a.prefix}*.jsonl.gz")
               if next((p for p in PRE if os.path.basename(f).startswith(p)), "") == a.prefix)
rows = {}
for f in files:
    C, inv = cells(read_jsonl(f), items, langs, 6, "samp")
    qids = [q for q in C if not np.isnan(C[q][0]).any()]
    if len(qids) < 30:
        print("skip (few complete items)", f, len(qids)); continue
    S = summarize(C, H, Hv, qids, 6); S["n_items"] = len(qids)
    rows[os.path.basename(f)[len(a.prefix):-6]] = S
print(f"{'model':18s} {'items':>5s} {'rho1':>6s} {'rho6':>6s} {'H_T1':>6s} {'H_corr':>6s} {'r_T1':>6s} {'r_corr':>6s} {'T@.8':>5s}")
for m, S in rows.items():
    Tn = 4 * (S['pi'] + S['ev']) / S['la'] if S['la'] > 0 else np.inf
    print(f"{m:18s} {S['n_items']:5d} {S['rho_T1']:6.3f} {S['rho_T6']:6.3f} {S['H_obs_T1']:6.2f} {S['H_true']:6.2f} {S['r_obs_T1_mean']:6.3f} {S['r_corr']:6.3f} {Tn:5.1f}")
ms = list(rows)
if len(ms) >= 4:
    R1 = np.array([rows[m]["r_obs_T1_each"] for m in ms])  # (models, T)
    corr = np.array([rows[m]["r_corr"] for m in ms])
    taus = [kendalltau(R1[:, t], R1[:, u])[0] for t, u in itertools.combinations(range(6), 2)]
    tc = [kendalltau(R1[:, t], corr)[0] for t in range(6)]
    top = [ms[int(np.argmax(R1[:, t]))] for t in range(6)]
    print(f"\nleaderboard by alignment r: Kendall tau between single templates mean {np.mean(taus):.2f} (min {np.min(taus):.2f}); "
          f"single template vs corrected: mean {np.mean(tc):.2f} (min {np.min(tc):.2f})")
    print("  top model under each template:", top, " | corrected top:", ms[int(np.argmax(corr))])
    Hs = np.array([rows[m]["H_obs_T1_each"] for m in ms]); Hc = np.array([rows[m]["H_true"] for m in ms])
    print(f"leaderboard by homogenization: tau single vs single mean {np.mean([kendalltau(Hs[:, t], Hs[:, u])[0] for t, u in itertools.combinations(range(6), 2)]):.2f}; "
          f"single vs corrected mean {np.mean([kendalltau(Hs[:, t], Hc)[0] for t in range(6)]):.2f}")
    print(f"corr across models of rho(1) with r_corr: {np.corrcoef([rows[m]['rho_T1'] for m in ms], corr)[0, 1]:.2f}")
if a.out:
    json.dump(rows, open(a.out, "w"), indent=1)
