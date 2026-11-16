"""Is a language's deviation culture-specific or a generic shift? For language l (T-averaged deviation from the mean of
the 8 base languages), correlate with the human deviation of its own country vs of every other extra country
(human deviations from the mean of the 8 base countries). Specificity = own r - mean r(other countries)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, G, LANGS, LANGS_EXTRA, LANGS_WIDE, RESOURCE, COUNTRY, read_jsonl
from analyze import cells, human_tables

T = 6; base, extra = list(LANGS), list(LANGS_EXTRA)
items = [it for it in read_jsonl(D + "/items.jsonl") if all(COUNTRY[l] in it["human"] for l in LANGS_WIDE)]
H, _ = human_tables(items, base + extra)
for tag, f in [(t, f) for t in sys.argv[1:] for f in ["wide", "widen_forced"]]:
    C, _ = cells(read_jsonl(f"{G}/{f}_{tag}.jsonl"), items, (base + extra) if f == "wide" else extra, T, "samp")
    CQ, _ = cells(read_jsonl(f"{G}/wide_{tag}.jsonl"), items, base + extra, T, "samp")
    qs = [q for q in C if not np.isnan(C[q][0]).any() and not np.isnan(CQ[q][0]).any()]
    off = len(base) if f == "wide" else 0
    d = np.stack([C[q][0][off:].mean(1) - CQ[q][0][:len(base)].mean() for q in qs])     # (Q, 16)
    h = np.stack([H[q][len(base):] - H[q][:len(base)].mean() for q in qs])               # (Q, 16)
    R = np.array([[np.corrcoef(d[:, i], h[:, j])[0, 1] for j in range(len(extra))] for i in range(len(extra))])
    own = np.diag(R); other = np.array([np.delete(R[i], i).mean() for i in range(len(extra))])
    hh = np.corrcoef(h.T); hsim = np.array([np.delete(hh[i], i).mean() for i in range(len(extra))])
    res = np.array([RESOURCE[l] for l in extra]); lo = res <= 2
    print(f"== {tag} [{'Qwen-translated' if f == 'wide' else 'NLLB-translated'}] items={len(qs)}: own-country r {own.mean():.2f}, "
          f"other-country r {other.mean():.2f}, specificity {np.mean(own - other):+.2f}; low-resource: own {own[lo].mean():.2f} other {other[lo].mean():.2f}; "
          f"rank of own country among 16: mean {np.mean([(R[i] > R[i, i]).sum() + 1 for i in range(len(extra))]):.1f}")
print(f"(human deviations of the 16 countries from the base-8 mean are themselves correlated: mean pairwise r = {hsim.mean():.2f})")
