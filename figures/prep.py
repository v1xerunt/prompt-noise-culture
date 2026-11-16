"""Compute derived quantities for figures that are not in the result text files."""
import json, itertools, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PP = ROOT
LANGS = ["en", "zh", "ja", "ko", "de", "ru", "es", "ar"]
COUNTRY = {"en": "United States", "zh": "China", "ja": "Japan", "ko": "South Korea", "de": "Germany",
           "ru": "Russia", "es": "Mexico", "ar": "Egypt"}

def rj(p):
    if not os.path.exists(p) and os.path.exists(p + ".gz"):
        import gzip
        with gzip.open(p + ".gz", "rt", encoding="utf-8") as f:
            return [json.loads(l) for l in f]
    return [json.loads(l) for l in open(p, encoding="utf-8")]

items = rj(f"{PP}/data/wvs/items.jsonl")
IT = {it["qid"]: it for it in items}

def cells(model, prefix="forced_"):
    by = {(r["qid"], r["lang"], r["t"]): r for r in rj(f"{PP}/answers/wvs/{prefix}{model}.jsonl")}
    C = {}
    for it in items:
        q = it["qid"]; K = len(it["options"])
        M = np.full((8, 6), np.nan)
        for i, l in enumerate(LANGS):
            for t in range(6):
                r = by.get((q, l, t))
                if r is None: continue
                a = np.array([x for x in r["ans"] if x is not None], float)
                if len(a) >= 5: M[i, t] = ((a - 1) / (K - 1)).mean()
        C[q] = M
    return C

def human(q):
    it = IT[q]; K = len(it["options"]); pos = np.arange(K) / (K - 1)
    return np.array([np.array(it["human"][COUNTRY[l]]) @ pos for l in LANGS])

out = {}
# (a) example items for Fig 1: per item, template profiles (centred within template) for 3 models
for m in ["gemma2-9b", "qwen35-9b", "llama31-8b"]:
    C = cells(m)
    cand = []
    for q, M in C.items():
        if np.isnan(M).any(): continue
        P = M - M.mean(0, keepdims=True)           # language deviations under each template
        lam = P.mean(1)
        pi = P - lam[:, None]
        cand.append((q, float(np.var(lam, ddof=1)), float((pi ** 2).mean()), P.tolist(), (human(q) - human(q).mean()).tolist()))
    out[f"profiles_{m}"] = cand
# (b) pooled template-vs-template deviations for scatter (one model)
for m in ["gemma2-9b", "qwen35-9b", "llama31-8b"]:
    C = cells(m)
    xs, ys = [], []
    for q, M in C.items():
        P = M - M.mean(0, keepdims=True)
        xs += P[:, 0].tolist(); ys += P[:, 1].tolist()
    out[f"scatter_{m}"] = [xs, ys]
# (c) residual correlation matrix (11 models)
models = ["qwen35-2b", "qwen35-4b", "qwen35-9b", "qwen25-7b", "qwen3-8b", "gemma3-4b", "gemma2-9b", "llama31-8b",
          "mistral-7b-v03", "olmo2-7b-inst", "phi35-mini"]
RES = {}
for m in models:
    C = cells(m); qs = sorted(C)
    RES[m] = np.concatenate([(C[q] - C[q].mean(1, keepdims=True) - C[q].mean(0, keepdims=True) + C[q].mean()).ravel() for q in qs])
R = np.array([[np.corrcoef(RES[a], RES[b])[0, 1] for b in models] for a in models])
out["resid_models"] = models; out["resid_corr"] = R.tolist()
iu = np.triu_indices(len(models), 1)
print("resid corr mean", R[iu].mean())
json.dump(out, open(os.path.join(os.path.dirname(__file__), "derived.json"), "w"))
