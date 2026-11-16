"""Paraphrase vs translation noise. Design: languages (non-English) x paraphrase p (3) x translator r (3), crossed.
Cell means M[l, p, r]; three-way random ANOVA without replication (expected mean squares):
  MS_L   = e + R s_LP + P s_LR + P R s_L
  MS_LP  = e + R s_LP          MS_LR = e + P s_LR          MS_LPR = e   (e = s_LPR + sampling)
Cross-language variance of a single (p, r) template = s_L + s_LP + s_LR + s_LPR + sampling.
Usage: python analyze_rep.py GEN_REP.jsonl [...]
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS, read_jsonl
from analyze import human_tables, COUNTRY


def ms_3way(M):
    L, P, R = M.shape
    g = M.mean()
    mL, mP, mR = M.mean((1, 2)), M.mean((0, 2)), M.mean((0, 1))
    mLP, mLR, mPR = M.mean(2), M.mean(1), M.mean(0)
    ss = lambda x: (x ** 2).sum()
    ms = dict(
        L=P * R * ss(mL - g) / (L - 1),
        LP=R * ss(mLP - mL[:, None] - mP[None] + g) / ((L - 1) * (P - 1)),
        LR=P * ss(mLR - mL[:, None] - mR[None] + g) / ((L - 1) * (R - 1)),
        LPR=ss(M - mLP[..., None] - mLR[:, None, :] - mPR[None] + mL[:, None, None] + mP[None, :, None] + mR[None, None] + 0 - g)
        / ((L - 1) * (P - 1) * (R - 1)))
    return ms


def main():
    items = {it["qid"]: it for it in read_jsonl(D + "/items.jsonl")}
    langs = [l for l in LANGS if l != "en"]
    for g in sys.argv[1:]:
        rows = read_jsonl(g)
        by = {(r["qid"], r["lang"], r["t"]): r for r in rows}
        comps, kept = [], 0
        for q, it in items.items():
            K = len(it["options"])
            M = np.full((len(langs), 3, 3), np.nan); V = np.zeros_like(M)
            for i, l in enumerate(langs):
                for p in range(3):
                    for r in range(3):
                        x = by.get((q, l, 3 * p + r))
                        if x is None:
                            continue
                        a = np.array([v for v in x["ans"] if v is not None], float)
                        if len(a) >= 5:
                            a = (a - 1) / (K - 1); M[i, p, r] = a.mean(); V[i, p, r] = a.var(ddof=1) / len(a)
            if np.isnan(M).any():
                continue
            kept += 1
            ms = ms_3way(M); ev = V.mean()
            c = dict(L=(ms["L"] - ms["LP"] - ms["LR"] + ms["LPR"]) / 9, LP=(ms["LP"] - ms["LPR"]) / 3,
                     LR=(ms["LR"] - ms["LPR"]) / 3, LPR=ms["LPR"] - ev, samp=ev)
            comps.append(c)
        S = {k: float(np.mean([c[k] for c in comps])) for k in comps[0]}
        tot = sum(S.values())
        print(f"== {os.path.basename(g)}  items={kept}  (7 non-English languages, 3 paraphrases x 3 translators)")
        for k, lab in [("L", "language (signal)"), ("LP", "language x paraphrase"), ("LR", "language x translator"),
                       ("LPR", "language x paraphrase x translator"), ("samp", "sampling / n")]:
            print(f"  {lab:38s} {S[k]:.4f}  {S[k] / tot:6.1%} of single-template cross-language variance")
        print(f"  rho(single template) = {S['L'] / tot:.3f}; translation-related share of noise = {(S['LR'] + S['LPR']) / (tot - S['L']):.1%}")
        print(f"  same English prompt, different translator: language-profile correlation = {(S['L'] + S['LP']) / tot:.3f}; "
              f"same translator, different paraphrase: {(S['L'] + S['LR']) / tot:.3f}")


if __name__ == "__main__":
    main()
