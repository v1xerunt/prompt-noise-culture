"""Three independent translations of the same 6 English templates into 16 languages:
Q = Qwen3.5-9B (wide_*), G = gemma-2-9b (wideg_forced_*), N = NLLB-200 3.3B (widen_forced_*).
Deviation d = x[q,l,t] - ref[q,t] (ref = mean over the 8 base languages from the Q run; identical prompts).
Per language and translator: stable deviation size (cross-template covariance), own-country alignment of the
T-averaged deviation (vs human deviation from the same reference countries), and cross-translator covariance.
Usage: python analyze_translator3.py MODEL_TAG [...]"""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, G, LANGS, LANGS_EXTRA, LANGS_WIDE, RESOURCE, COUNTRY, read_jsonl
from analyze import cells, human_tables

T = 6
items = [it for it in read_jsonl(D + "/items.jsonl") if all(COUNTRY[l] in it["human"] for l in LANGS_WIDE)]
base, extra = list(LANGS), list(LANGS_EXTRA)
H, _ = human_tables(items, base + extra)
splits = [(list(A), [t for t in range(T) if t not in A]) for A in itertools.combinations(range(T), 3)]
cov = lambda x, y: np.mean((x - x.mean()) * (y - y.mean()))
for tag in sys.argv[1:]:
    CQ, _ = cells(read_jsonl(f"{G}/wide_{tag}.jsonl"), items, base + extra, T, "samp")
    runs = {"Q": {q: CQ[q][0][len(base):] for q in CQ}}
    for k, f in [("G", "wideg_forced"), ("N", "widen_forced")]:
        C, _ = cells(read_jsonl(f"{G}/{f}_{tag}.jsonl"), items, extra, T, "samp")
        runs[k] = {q: C[q][0] for q in C}
    qs = [q for q in CQ if not np.isnan(CQ[q][0]).any() and all(not np.isnan(runs[k][q]).any() for k in "GN")]
    ref = {q: CQ[q][0][:len(base)].mean(0) for q in qs}
    dev = {k: np.stack([runs[k][q] - ref[q] for q in qs]) for k in runs}             # (Q, 16, T)
    hd = np.stack([H[q][len(base):] - H[q][:len(base)].mean() for q in qs])          # (Q, 16)
    print(f"== {tag}: items={len(qs)}  (x1000 for covariances)")
    print(f"  {'lang':4s} {'res':>3s} | stable dev  Q    G    N  | cross QG   QN   GN | own-country r   Q     G     N")
    rows = []
    for i, l in enumerate(extra):
        w = {k: np.mean([cov(dev[k][:, i, A].mean(1), dev[k][:, i, B].mean(1)) for A, B in splits]) for k in "QGN"}
        x = {a + b: np.mean([cov(dev[a][:, i, A].mean(1), dev[b][:, i, B].mean(1)) for A, B in splits]) for a, b in ["QG", "QN", "GN"]}
        r = {k: np.corrcoef(dev[k][:, i].mean(1), hd[:, i])[0, 1] for k in "QGN"}
        rows.append((l, RESOURCE[l], w, x, r))
    for l, res, w, x, r in sorted(rows, key=lambda z: -z[1]):
        print(f"  {l:4s} {res:3d} | {1000 * w['Q']:5.1f} {1000 * w['G']:5.1f} {1000 * w['N']:5.1f} | "
              f"{1000 * x['QG']:5.1f} {1000 * x['QN']:5.1f} {1000 * x['GN']:5.1f} | {r['Q']:13.2f} {r['G']:5.2f} {r['N']:5.2f}")
    for name, sel in [("class<=2", lambda z: z <= 2), ("class 3", lambda z: z == 3), ("class>=4", lambda z: z >= 4)]:
        S = [z for z in rows if sel(z[1])]
        m = lambda f: np.mean([f(z) for z in S])
        print(f"  {name:8s}: stable dev Q {1000 * m(lambda z: z[2]['Q']):.1f} G {1000 * m(lambda z: z[2]['G']):.1f} N {1000 * m(lambda z: z[2]['N']):.1f} | "
              f"LLM-vs-NLLB shared share {m(lambda z: (z[3]['QN'] + z[3]['GN']) / 2 / np.sqrt(z[2]['N'] * (z[2]['Q'] + z[2]['G']) / 2 + 1e-12)):.2f} | "
              f"own-country r Q {m(lambda z: z[4]['Q']):.2f} G {m(lambda z: z[4]['G']):.2f} N {m(lambda z: z[4]['N']):.2f}")
