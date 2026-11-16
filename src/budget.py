"""Fixed budget of B answers per (item, language): T templates x n samples, T*n = B. Which allocation recovers the
language effect best? Truth proxy: the full 6-template x 40-sample cell means (language deviations).
For each allocation, subsample templates and samples, compute the language-deviation vector, and report its correlation
with the full-data vector computed from the *other* templates' data... simpler and unbiased: report the theoretical
reliability and the empirical test-retest correlation between two disjoint draws with the same allocation."""
import os, sys, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, G, LANGS, read_jsonl

items = read_jsonl(D + "/items.jsonl"); langs = list(LANGS)
rng = np.random.default_rng(0)
for tag in sys.argv[1:]:
    by = {(r["qid"], r["lang"], r["t"]): r for r in read_jsonl(f"{G}/{tag}.jsonl")}
    A = {}
    for it in items:
        K = len(it["options"])
        A[it["qid"]] = np.array([[[(x - 1) / (K - 1) for x in by[(it["qid"], l, t)]["ans"]] for t in range(6)] for l in langs])  # (L,6,40)
    print(f"== {tag}: test-retest correlation of language profiles between two disjoint designs with the same budget")
    for T, n in [(1, 6), (2, 3), (3, 2), (6, 1), (1, 20), (3, 6), (1, 2), (2, 1)]:
        rs = []
        for rep in range(200):
            num = den = 0.0
            for q, X in A.items():
                ts = rng.permutation(6)
                t1, t2 = ts[:T], ts[T:2 * T] if 2 * T <= 6 else ts[:T]  # disjoint templates when possible
                s = rng.permutation(40)
                x1 = X[:, t1][:, :, s[:n]].mean((1, 2)); x2 = X[:, t2][:, :, s[n:2 * n]].mean((1, 2))
                x1 -= x1.mean(); x2 -= x2.mean()
                num += (x1 * x2).sum(); den += 0.5 * ((x1 ** 2).sum() + (x2 ** 2).sum())
            rs.append(num / den)
        note = "" if 2 * T <= 6 else " (same templates, only samples differ)"
        print(f"  T={T} x n={n:2d} (budget {T * n:2d}): retest r = {np.mean(rs):.3f}{note}")
