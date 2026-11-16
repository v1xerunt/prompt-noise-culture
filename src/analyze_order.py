"""Option-order facet (labelled items only). Original order (forced_*) vs reversed option order (rev_forced_*; answers
mapped back k -> K+1-k). Cells M[l, t, o]; three-way random ANOVA without replication (see analyze_rep.ms_3way):
  s_L, s_LT (language x template), s_LO (language x order), s_LTO (+ sampling), and order main effect (primacy/recency).
Also the validity check: correlation of T-averaged language profiles across orders vs within order (template split).
Usage: python analyze_order.py MODEL_TAG [...]"""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, G, LANGS, read_jsonl
from analyze_rep import ms_3way
from analyze import human_tables

langs = list(LANGS)
items = [it for it in read_jsonl(D + "/items.jsonl") if len(it["options"]) < 10]
H, Hv = human_tables(items, langs)


def load(path, rev):
    out = {}
    for r in read_jsonl(path):
        K = r["K"]
        if K == 10:
            continue
        a = np.array([(K + 1 - x if rev else x) for x in r["ans"] if x is not None], float)
        a = (a - 1) / (K - 1)
        out[(r["qid"], r["lang"], r["t"])] = (a.mean(), a.var(ddof=1) / len(a), (a == 0).mean() if not rev else (a == 1).mean())
    return out


for tag in sys.argv[1:]:
    A, B = load(f"{G}/forced_{tag}.jsonl", False), load(f"{G}/rev_forced_{tag}.jsonl", True)
    comps, prof_w, prof_x, shift, Ms = [], [], [], [], {}
    have = {k[0] for k in B}
    items = [it for it in items if it["qid"] in have]
    for it in items:
        q = it["qid"]
        M = np.array([[[A[(q, l, t)][0], B[(q, l, t)][0]] for t in range(6)] for l in langs])
        V = np.array([[[A[(q, l, t)][1], B[(q, l, t)][1]] for t in range(6)] for l in langs])
        Ms[q] = M
        ms = ms_3way(M); P, R = 6, 2; ev = V.mean()
        comps.append(dict(L=(ms["L"] - ms["LP"] - ms["LR"] + ms["LPR"]) / (P * R), LT=(ms["LP"] - ms["LPR"]) / R,
                          LO=(ms["LR"] - ms["LPR"]) / P, LTO=ms["LPR"] - ev, samp=ev))
        shift.append(M[:, :, 1].mean() - M[:, :, 0].mean())
    S = {k: float(np.mean([c[k] for c in comps])) for k in comps[0]}
    tot = sum(S.values())
    print(f"== {tag}: {len(items)} labelled items, 8 languages x 6 templates x 2 option orders")
    for k, lab in [("L", "language (signal)"), ("LT", "language x template"), ("LO", "language x option order"),
                   ("LTO", "language x template x order"), ("samp", "sampling / n")]:
        print(f"  {lab:30s} {S[k]:.4f}  {S[k] / tot:6.1%} of single-cell cross-language variance")
    print(f"  rho(single template, single order) = {S['L'] / tot:.3f}")
    print(f"  order main effect (reversed - original, scale units): {np.mean(shift):+.3f}  (positive = answers move toward the option shown first)")
    # validity: T-averaged language profile under order A vs order B, vs within-order template split (3+3)
    cx, cw = [], []
    for Aset in itertools.combinations(range(6), 3):
        Bset = [t for t in range(6) if t not in Aset]
        x1 = np.concatenate([Ms[q][:, list(Aset), 0].mean(1) - Ms[q][:, list(Aset), 0].mean() for q in Ms])
        x2 = np.concatenate([Ms[q][:, Bset, 0].mean(1) - Ms[q][:, Bset, 0].mean() for q in Ms])
        y2 = np.concatenate([Ms[q][:, Bset, 1].mean(1) - Ms[q][:, Bset, 1].mean() for q in Ms])
        cw.append(np.corrcoef(x1, x2)[0, 1]); cx.append(np.corrcoef(x1, y2)[0, 1])
    print(f"  3-template language profiles: same order, other templates r = {np.mean(cw):.3f}; other order, other templates r = {np.mean(cx):.3f}")

    # alignment and homogenization when the estimand averages over templates AND option orders
    Hd = np.concatenate([H[q] - H[q].mean() for q in Ms])
    kap = np.mean([np.var(H[q], ddof=1) - Hv[q].mean() for q in Ms])
    def r_of(f):
        return np.corrcoef(np.concatenate([f(Ms[q]) - f(Ms[q]).mean() for q in Ms]), Hd)[0, 1]
    noise = S["LT"], S["LO"], S["LTO"] + S["samp"]
    rel = lambda nT, nO: S["L"] / (S["L"] + noise[0] / nT + noise[1] / nO + noise[2] / (nT * nO))
    r1 = np.mean([r_of(lambda M, t=t, o=o: M[:, t, o]) for t in range(6) for o in range(2)])
    r_t6 = np.mean([r_of(lambda M, o=o: M[:, :, o].mean(1)) for o in range(2)])
    r_all = r_of(lambda M: M.mean((1, 2)))
    # template-only correction within a fixed order (what the main analysis did): language effect incl. L x O
    lam_fixed = S["L"] + S["LO"]; rel_fixed6 = lam_fixed / (lam_fixed + S["LT"] / 6 + (S["LTO"] + S["samp"]) / 6)
    print(f"  alignment r: single cell {r1:.3f} | 6 templates, one order {r_t6:.3f} -> template-only corrected {r_t6 / np.sqrt(rel_fixed6):.3f} | "
          f"6 templates x 2 orders {r_all:.3f} -> fully corrected {r_all / np.sqrt(rel(6, 2)):.3f}")
    print(f"  homogenization H: single cell {(S['L'] + sum(noise)) / kap:.2f} | template-only corrected {lam_fixed / kap:.2f} | "
          f"order-invariant {S['L'] / kap:.2f}")

    # item bootstrap for the fully corrected r and the order-invariant H
    rng = np.random.default_rng(0); qs = list(Ms); B = []
    cmap = {it["qid"]: c for it, c in zip(items, comps)}
    for _ in range(1000):
        b = list(rng.choice(qs, len(qs)))
        Sb = {k: np.mean([cmap[q][k] for q in b]) for k in cmap[qs[0]]}
        nb = Sb["LT"], Sb["LO"], Sb["LTO"] + Sb["samp"]
        relb = Sb["L"] / (Sb["L"] + nb[0] / 6 + nb[1] / 2 + nb[2] / 12)
        X = np.concatenate([Ms[q].mean((1, 2)) - Ms[q].mean() for q in b]); Y = np.concatenate([H[q] - H[q].mean() for q in b])
        kb = np.mean([np.var(H[q], ddof=1) - Hv[q].mean() for q in b])
        lf = Sb["L"] + Sb["LO"]; relf = lf / (lf + Sb["LT"] / 6 + (Sb["LTO"] + Sb["samp"]) / 6)
        Xf = np.concatenate([Ms[q][:, :, 0].mean(1) - Ms[q][:, :, 0].mean() for q in b])
        B.append([np.corrcoef(X, Y)[0, 1] / np.sqrt(max(relb, 1e-3)), np.corrcoef(Xf, Y)[0, 1] / np.sqrt(max(relf, 1e-3)), Sb["L"] / kb, lf / kb])
    B = np.array(B); pc = lambda j: f"[{np.percentile(B[:, j], 2.5):.2f}, {np.percentile(B[:, j], 97.5):.2f}]"
    print(f"  bootstrap 95% CI: fully corrected r {pc(0)}; template-only corrected r (original order) {pc(1)}; "
          f"order-invariant H {pc(2)}; template-only H {pc(3)}; P(full r > template-only r) = {np.mean(B[:, 0] > B[:, 1]):.2f}")
