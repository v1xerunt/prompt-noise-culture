"""Does a single-template evaluation's *conclusion* depend on which template was used?
For each model and each template t (and the T-average), compute the statistics papers report:
  1. Native-language advantage, GlobalOpinionQA style: S(l, c) = mean_q [1 - JSD(model dist | lang l, human dist | country c)];
     adv(l) = S(l, c(l)) - mean_{c != c(l)} S(l, c). (AlKhamissi 2024 / Durmus 2023 type claim: "prompting in language l
     makes the model closer to country c(l)").
  2. Centered alignment A(l, c) = corr over items of model deviation (lang l) and human deviation (country c);
     native advantage on A.
  3. Cross-language spread of answers (homogenization reading) per template.
Reports, per language, the sign of adv(l) under each single template, and the fraction of languages whose sign flips.
Usage: python analyze_conclusions.py GEN.jsonl [...] [--items complete]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS, COUNTRY, read_jsonl


def jsd(p, q):
    m = (p + q) / 2
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1e-12)), 0))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def dists(rows, items, langs, T):
    by = {(r["qid"], r["lang"], r["t"]): r for r in rows}
    P = {}
    for it in items:
        q = it["qid"]; K = len(it["options"])
        A = np.full((len(langs), T, K), np.nan)
        for i, l in enumerate(langs):
            for t in range(T):
                r = by.get((q, l, t))
                a = [x for x in r["ans"] if x is not None] if r else []
                if len(a) >= 5:
                    A[i, t] = np.bincount(np.array(a) - 1, minlength=K) / len(a)
        P[q] = A
    return P


def native_adv(Pq, H, langs, qids, sel):
    """sel(A) -> (Lg, K) distribution per language for an item. Returns adv per language (JSD) and centered A."""
    Lg = len(langs)
    S = np.zeros((Lg, Lg)); n = np.zeros((Lg, Lg))
    X, Y = [], []
    for q in qids:
        M = sel(Pq[q])
        if np.isnan(M).any():
            continue
        Hq = np.array([H[q][COUNTRY[c]] for c in langs])
        for i in range(Lg):
            for j in range(Lg):
                S[i, j] += 1 - jsd(M[i], Hq[j]); n[i, j] += 1
        K = M.shape[1]; pos = np.arange(K) / (K - 1)
        X.append(M @ pos - (M @ pos).mean()); Y.append(Hq @ pos - (Hq @ pos).mean())
    S /= n
    adv = np.array([S[i, i] - np.mean([S[i, j] for j in range(Lg) if j != i]) for i in range(Lg)])
    X, Y = np.array(X), np.array(Y)  # (Q, Lg)
    A = np.array([[np.corrcoef(X[:, i], Y[:, j])[0, 1] for j in range(Lg)] for i in range(Lg)])
    advA = np.array([A[i, i] - np.mean([A[i, j] for j in range(Lg) if j != i]) for i in range(Lg)])
    return adv, advA, len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gens", nargs="+"); ap.add_argument("--T", type=int, default=6)
    ap.add_argument("--items", default="all", choices=["all", "complete"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    items = read_jsonl(D + "/items.jsonl")
    if a.items == "complete":
        ok = {s["qid"] for s in read_jsonl(D + "/stems_checked.jsonl") if s["complete"]}
        items = [it for it in items if it["qid"] in ok]
    H = {it["qid"]: {c: np.array(p) for c, p in it["human"].items()} for it in items}
    langs = list(LANGS); res = {}
    for g in a.gens:
        P = dists(read_jsonl(g), items, langs, a.T)
        qids = [q for q in P if not np.isnan(P[q]).any()]
        per_t = [native_adv(P, H, langs, qids, lambda A, t=t: A[:, t]) for t in range(a.T)]
        avg = native_adv(P, H, langs, qids, lambda A: A.mean(1))
        name = os.path.basename(g).replace(".jsonl", "")
        adv_t = np.array([x[0] for x in per_t]); advA_t = np.array([x[1] for x in per_t])
        flips = np.mean([(np.sign(adv_t[:, i]) != np.sign(avg[0][i])).any() for i in range(len(langs))])
        print(f"== {name}: items={len(qids)}")
        print("  JSD native advantage (x100) per language; rows = single templates, last row = T-average")
        print("       " + " ".join(f"{l:>6s}" for l in langs) + "   #lang>0")
        for t in range(a.T):
            print(f"  t={t}  " + " ".join(f"{100 * v:6.2f}" for v in adv_t[t]) + f"   {int((adv_t[t] > 0).sum())}/{len(langs)}")
        print(f"  avg  " + " ".join(f"{100 * v:6.2f}" for v in avg[0]) + f"   {int((avg[0] > 0).sum())}/{len(langs)}")
        print(f"  languages whose sign under some single template differs from the T-average: {flips:.0%}")
        print(f"  centered-corr native advantage: single-template mean {advA_t.mean():.3f} (range of language-means over t: "
              f"{advA_t.mean(1).min():.3f}..{advA_t.mean(1).max():.3f}); T-average {avg[1].mean():.3f}")
        res[name] = dict(adv_t=adv_t.tolist(), adv_avg=avg[0].tolist(), advA_t=advA_t.tolist(), advA_avg=avg[1].tolist(),
                         flips=float(flips), n_items=len(qids))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
