"""Where does the language x template interaction live? Interaction residuals e_lt = M_lt - m_l - m_t + g per item;
report mean squared residual by language, by template, and by scale type (10-point vs labelled), net of sampling variance.
Usage: python noise_profile.py GEN.jsonl [...] [--langs base|wide]"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS, LANGS_WIDE, RESOURCE, read_jsonl
from analyze import cells

ap = argparse.ArgumentParser(); ap.add_argument("gens", nargs="+"); ap.add_argument("--langs", default="base"); ap.add_argument("--T", type=int, default=6)
a = ap.parse_args()
items = read_jsonl(D + "/items.jsonl"); langs = list(LANGS if a.langs == "base" else LANGS_WIDE)
for g in a.gens:
    C, inv = cells(read_jsonl(g), items, langs, a.T, "samp")
    qids = [q for q in C if not np.isnan(C[q][0]).any()]
    Lg, T = len(langs), a.T
    corr = Lg * T / ((Lg - 1) * (T - 1))  # unbiasing factor for the residual mean square
    byl, byt, byk = np.zeros(Lg), np.zeros(T), {"10pt": [], "labelled": []}
    K = {it["qid"]: len(it["options"]) for it in items}
    for q in qids:
        M, V = C[q]
        R = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
        net = R ** 2 * corr - V
        byl += net.mean(1); byt += net.mean(0)
        byk["10pt" if K[q] == 10 else "labelled"].append(net.mean())
    byl /= len(qids); byt /= len(qids)
    print(f"== {os.path.basename(g)} items={len(qids)}  (mean squared lang x template residual, net of sampling)")
    print("  by language: " + "  ".join(f"{l}:{v:.4f}" + (f"(R{RESOURCE[l]})" if a.langs != "base" else "") for l, v in zip(langs, byl)))
    print("  by template: " + "  ".join(f"t{t}:{v:.4f}" for t, v in enumerate(byt)))
    print("  by scale:    " + "  ".join(f"{k}:{np.mean(v):.4f} (n={len(v)})" for k, v in byk.items()))
    if a.langs != "base":
        r = np.corrcoef([RESOURCE[l] for l in langs], byl)[0, 1]
        print(f"  corr(resource class, interaction noise) over languages = {r:.2f}")
