"""Language-specific position bias: for each language, the mean shift of answers (scale units, original orientation)
when the option list is reversed. Positive = toward whichever option is shown first (primacy); negative = recency.
If this differs across languages, a fixed option order turns it into an apparent stable 'language effect'."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import G, LANGS, read_jsonl

def means(path, rev):
    out = {}
    for r in read_jsonl(path):
        if r["K"] == 10:
            continue
        a = np.array([(r["K"] + 1 - x if rev else x) for x in r["ans"] if x is not None], float)
        out[(r["qid"], r["lang"], r["t"])] = ((a - 1) / (r["K"] - 1)).mean()
    return out

for tag in sys.argv[1:]:
    A, B = means(f"{G}/forced_{tag}.jsonl", False), means(f"{G}/rev_forced_{tag}.jsonl", True)
    keys = [k for k in B if k in A]
    pb = {l: np.mean([B[k] - A[k] for k in keys if k[1] == l]) for l in LANGS}
    v = np.array(list(pb.values()))
    print(f"== {tag}: position bias by language (+ primacy / - recency): " + "  ".join(f"{l} {x:+.3f}" for l, x in pb.items())
          + f" | spread across languages SD {v.std(ddof=1):.3f}")
