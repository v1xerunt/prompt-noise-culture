"""Is the language x template interaction a property of the prompt string (shared across models) or model-specific?
For each model, residuals e[q,l,t] = M - row mean - col mean + grand mean (per item). Correlate residuals between
models over all (q,l,t); compare with the correlation expected if residuals were pure model-specific noise (0), and
with the same for the language main effects (lambda). Also: share of interaction variance that is common to all models
(first principal component / mean pairwise correlation)."""
import os, sys, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, G, LANGS, read_jsonl
from analyze import cells

models = ["qwen35-2b", "qwen35-4b", "qwen35-9b", "qwen3-4b-inst2507", "qwen3-8b", "qwen3-32b", "qwen25-7b", "qwen25-32b", "qwen25-72b",
          "gemma3-4b", "gemma2-9b", "gemma2-27b", "llama3-8b", "llama31-8b", "llama31-70b", "mistral-7b-v03", "olmo2-7b-inst", "phi35-mini"]
items = read_jsonl(D + "/items.jsonl"); langs = list(LANGS)
RES, LAM = {}, {}
for m in models:
    C, _ = cells(read_jsonl(f"{G}/forced_{m}.jsonl"), items, langs, 6, "samp")
    qs = sorted(C)
    RES[m] = np.concatenate([(C[q][0] - C[q][0].mean(1, keepdims=True) - C[q][0].mean(0, keepdims=True) + C[q][0].mean()).ravel() for q in qs])
    LAM[m] = np.concatenate([C[q][0].mean(1) - C[q][0].mean() for q in qs])
pairs = list(itertools.combinations(models, 2))
rr = np.array([np.corrcoef(RES[a], RES[b])[0, 1] for a, b in pairs])
rl = np.array([np.corrcoef(LAM[a], LAM[b])[0, 1] for a, b in pairs])
print(f"between-model correlation of lang x template residuals: mean {rr.mean():.3f}  (min {rr.min():.3f}, max {rr.max():.3f})")
print(f"between-model correlation of language effects (T-avg):  mean {rl.mean():.3f}")
fam = lambda m: m[:4]
same = np.array([fam(a) == fam(b) for a, b in pairs])
print(f"residual corr same family {rr[same].mean():.3f} (n={same.sum()}) vs different family {rr[~same].mean():.3f}")
X = np.stack([RES[m] / RES[m].std() for m in models])
ev = np.linalg.eigvalsh(np.corrcoef(X))[::-1]
print(f"residual correlation matrix: first eigenvalue share {ev[0] / ev.sum():.2f} (1/{len(models)} = {1 / len(models):.2f} if independent)")
# shared residual: average across models; how much of each model's interaction variance does it explain?
avg = X.mean(0)
print("R^2 of each model's residual on the mean of the OTHER models' residuals:")
for i, m in enumerate(models):
    o = np.delete(X, i, 0).mean(0)
    print(f"  {m:16s} {np.corrcoef(X[i], o)[0, 1] ** 2:.3f}")
