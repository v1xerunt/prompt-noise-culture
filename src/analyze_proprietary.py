"""Variance decomposition for models queried once per prompt (the proprietary models).
Usage: python analyze_proprietary.py ANSWERS.jsonl [...] [--boot 1000]
Same estimator as analyze.py, except that each cell holds a single answer. Sampling noise is then not
identifiable and is folded into the language x template term (cell sampling variance set to zero).
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS, read_jsonl
from analyze import human_tables, summarize, profile_corr


def cells_single(rows, items, langs, T):
    by = {(r["qid"], r["lang"], r["t"]): r for r in rows}
    out = {}
    for it in items:
        q = it["qid"]; K = len(it["options"])
        M = np.full((len(langs), T), np.nan)
        for i, l in enumerate(langs):
            for t in range(T):
                r = by.get((q, l, t))
                a = [x for x in (r["ans"] if r else []) if x is not None]
                if a:
                    M[i, t] = np.mean([(x - 1) / (K - 1) for x in a])
        out[q] = (M, np.zeros_like(M))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gens", nargs="+"); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--T", type=int, default=6)
    a = ap.parse_args()
    items = read_jsonl(D + "/items.jsonl"); langs = list(LANGS)
    H, Hv = human_tables(items, langs)
    for g in a.gens:
        C = cells_single(read_jsonl(g), items, langs, a.T)
        qids = [q for q in C if not np.isnan(C[q][0]).any()]
        S = summarize(C, H, Hv, qids, a.T)
        rng = np.random.default_rng(0); B = []
        for _ in range(a.boot):
            b = summarize(C, H, Hv, list(rng.choice(qids, len(qids))), a.T)
            B.append([b["rho_T1"], b["H_true"]])
        B = np.array(B)
        ci = lambda j: [float(np.percentile(B[:, j], 2.5)), float(np.percentile(B[:, j], 97.5))]
        same = sum(np.ptp(C[q][0]) == 0 for q in qids)
        name = os.path.basename(g).replace(".jsonl", "")
        print(f"== {name} items={len(qids)} (one answer per prompt)")
        print(f"  components: lang {S['la']:.4f}  tmpl {S['th']:.4f}  lang x tmpl (incl. sampling) {S['pi']:.4f}  human country {S['kappa']:.4f}")
        print(f"  rho(T=1) {S['rho_T1']:.3f} CI {ci(0)}  test-retest {profile_corr(C, qids, a.T):.3f}")
        print(f"  variation ratio: single template {S['H_obs_T1']:.3f} (each {[round(x, 3) for x in S['H_obs_T1_each']]})  corrected {S['H_true']:.4f} CI {ci(1)}")
        print(f"  single-template alignment r: {[round(x, 3) for x in S['r_obs_T1_each']]}")
        print(f"  items with identical answers in all {len(langs) * a.T} prompts: {same}/{len(qids)}")


if __name__ == "__main__":
    main()
