"""Is a language's stable deviation a uniform response-style shift or item-specific content?
For language l: true deviation d_q (T-averaged deviation from the cross-language mean, noise removed by cross-template
products). Split E[d^2] into mean shift^2 (same direction on every item = style, e.g. preferring low option numbers)
and item-specific variance. Also: share of the shift explained by option position (do answers move toward option 1?)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, G, LANGS_WIDE, RESOURCE, COUNTRY, read_jsonl
from analyze import cells

langs = list(LANGS_WIDE)
items = [it for it in read_jsonl(D + "/items.jsonl") if all(COUNTRY[l] in it["human"] for l in langs)]
for tag in sys.argv[1:]:
    C, _ = cells(read_jsonl(f"{G}/wide_{tag}.jsonl"), items, langs, 6, "samp")
    qs = [q for q in C if not np.isnan(C[q][0]).any()]
    Dv = np.stack([C[q][0] - C[q][0].mean(0, keepdims=True) for q in qs])  # (Q, L, T)
    print(f"== {tag}  (x1000)   {'lang':4s} res  total  shift^2  item-specific  mean shift (scale units)")
    out = []
    for i, l in enumerate(langs):
        d = Dv[:, i, :]
        tot = np.mean([(d[:, t] * d[:, u]).mean() for t in range(6) for u in range(6) if t != u])
        shift = np.mean([d[:, t].mean() * d[:, u].mean() for t in range(6) for u in range(6) if t != u])
        out.append((l, RESOURCE[l], tot, shift, tot - shift, d.mean()))
    for l, r, tot, sh, it_, m in sorted(out, key=lambda x: -x[1]):
        print(f"  {'':18s} {l:4s} {r:3d} {1000 * tot:6.2f} {1000 * sh:7.2f} {1000 * it_:12.2f}   {m:+.3f}")
    res = np.array([x[1] for x in out]); sh = np.array([x[3] / max(x[2], 1e-9) for x in out])
    print(f"  share of stable deviation that is a uniform shift: class<=2 {sh[res <= 2].mean():.2f}, class 3 {sh[res == 3].mean():.2f}, class>=4 {sh[res >= 4].mean():.2f}")
