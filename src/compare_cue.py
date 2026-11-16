"""Language cue vs country cue (Pawar et al. 2610.31199 style comparison).
Language design: same question translated into language l. Cue design: English question + "answer as a person from c".
For each design: effect variance read off a single template (naive) vs corrected (s_la), and alignment with humans.
Usage: python compare_cue.py LANG_GEN.jsonl CUE_GEN.jsonl"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS, read_jsonl
from analyze import human_tables, cells, summarize

items = read_jsonl(D + "/items.jsonl"); langs = list(LANGS); H, Hv = human_tables(items, langs)
out = {}
for tag, g in zip(["language", "country cue"], sys.argv[1:3]):
    C, _ = cells(read_jsonl(g), items, langs, 6, "samp")
    qids = [q for q in C if not np.isnan(C[q][0]).any()]
    S = summarize(C, H, Hv, qids, 6)
    out[tag] = S
    print(f"{tag:12s} items={len(qids)}  naive effect var (T=1) {S['la'] + S['pi'] + S['ev']:.4f}  corrected {S['la']:.4f}  "
          f"rho(1) {S['rho_T1']:.3f}  r_obs(T=1) {S['r_obs_T1_mean']:.3f}  r_corr {S['r_corr']:.3f}  H_true {S['H_true']:.3f}")
L, Cc = out["language"], out["country cue"]
naive = (L["la"] + L["pi"] + L["ev"]) / (Cc["la"] + Cc["pi"] + Cc["ev"]); corr = L["la"] / Cc["la"]
print(f"language / country-cue effect variance: single template {naive:.2f}x  ->  corrected {corr:.2f}x")
print(f"  (in SD units: {np.sqrt(naive):.2f}x -> {np.sqrt(corr):.2f}x)")

# item bootstrap (same resampled items in both designs)
from analyze import decompose
CL, _ = cells(read_jsonl(sys.argv[1]), items, langs, 6, "samp"); CC, _ = cells(read_jsonl(sys.argv[2]), items, langs, 6, "samp")
qs = [q for q in CL if not np.isnan(CL[q][0]).any() and not np.isnan(CC[q][0]).any()]
dL = {q: decompose(*CL[q]) for q in qs}; dC = {q: decompose(*CC[q]) for q in qs}
rng = np.random.default_rng(0); B = []
for _ in range(2000):
    b = rng.choice(qs, len(qs))
    m = lambda d, k: np.mean([d[q][k] for q in b])
    nv = (m(dL, "la") + m(dL, "pi") + m(dL, "ev")) / (m(dC, "la") + m(dC, "pi") + m(dC, "ev"))
    B.append([nv, m(dL, "la") / m(dC, "la")])
B = np.array(B)
print(f"bootstrap (common items n={len(qs)}): single-template ratio 95% CI [{np.percentile(B[:, 0], 2.5):.2f}, {np.percentile(B[:, 0], 97.5):.2f}]; "
      f"corrected ratio CI [{np.percentile(B[:, 1], 2.5):.2f}, {np.percentile(B[:, 1], 97.5):.2f}]; P(corrected ratio < 1) = {np.mean(B[:, 1] < 1):.3f}")
