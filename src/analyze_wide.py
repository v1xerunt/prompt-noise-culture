"""24 languages. Per language l, from deviations d_qlt = x_qlt - mean_l' x_ql't (same template t):
  naive deviation^2   = avg_t d_qlt^2                    (what a single-template study sees)
  true deviation^2    = avg_{t != u} d_qlt d_qlu         (template noise is independent across t, so it drops out)
  noise               = naive - true
  reliability rho_l   = true / naive  (pooled over items)
  own-country alignment: corr over items of d_ql. with human deviation h_ql (country of l, centered over the 24 countries);
  single template r_l(T=1) vs disattenuated r_l = r_l(T=6) / sqrt(rho_l(6)).
Then relate each per-language quantity to the resource class. Usage: python analyze_wide.py GEN.jsonl [...]"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS_WIDE, RESOURCE, COUNTRY, read_jsonl
from analyze import human_tables, cells, summarize

T = 6
langs = list(LANGS_WIDE)
items = [it for it in read_jsonl(D + "/items.jsonl") if all(COUNTRY[l] in it["human"] for l in langs)]
H, Hv = human_tables(items, langs)
out = {}
for g in sys.argv[1:]:
    C, inv = cells(read_jsonl(g), items, langs, T, "samp")
    qids = [q for q in C if not np.isnan(C[q][0]).any()]
    S = summarize(C, H, Hv, qids, T)
    Lg = len(langs)
    naive = np.zeros(Lg); true = np.zeros(Lg); r1 = np.zeros(Lg); r6 = np.zeros(Lg); hum = np.zeros(Lg)
    Dv = np.stack([C[q][0] - C[q][0].mean(0, keepdims=True) for q in qids])  # (Q, Lg, T)
    Hd = np.stack([H[q] - H[q].mean() for q in qids])                          # (Q, Lg)
    for i in range(Lg):
        d = Dv[:, i, :]
        naive[i] = (d ** 2).mean()
        prods = [(d[:, t] * d[:, u]).mean() for t in range(T) for u in range(T) if t != u]
        true[i] = np.mean(prods)
        r1[i] = np.mean([np.corrcoef(d[:, t], Hd[:, i])[0, 1] for t in range(T)])
        r6[i] = np.corrcoef(d.mean(1), Hd[:, i])[0, 1]
        hum[i] = (Hd[:, i] ** 2).mean()
    rho1 = true / naive
    rho6 = true / (true + (naive - true) / T)
    rcorr = r6 / np.sqrt(np.clip(rho6, 1e-3, None))
    res = np.array([RESOURCE[l] for l in langs])
    name = os.path.basename(g).replace(".jsonl", "")
    print(f"== {name}: {len(langs)} languages, items={len(qids)}; pooled rho(1) {S['rho_T1']:.3f}, H T=1 {S['H_obs_T1']:.2f} -> {S['H_true']:.2f}, "
          f"r T=1 {S['r_obs_T1_mean']:.3f} -> {S['r_corr']:.3f}")
    print(f"  {'lang':5s} {'res':>3s} {'naive dev2':>10s} {'true dev2':>9s} {'rho_l(1)':>8s} {'human dev2':>10s} {'r_l(T=1)':>8s} {'r_l corr':>8s} {'invalid':>7s}")
    for i in np.argsort(-res, kind="stable"):
        l = langs[i]
        print(f"  {l:5s} {res[i]:3d} {naive[i]:10.4f} {true[i]:9.4f} {rho1[i]:8.2f} {hum[i]:10.4f} {r1[i]:8.3f} {rcorr[i]:8.3f} {inv[l]:7.3f}")
    sp = lambda x: spearmanr(res, x)[0]
    print(f"  Spearman with resource class: naive dev {sp(naive):.2f} | true dev {sp(true):.2f} | noise {sp(naive - true):.2f} | "
          f"rho_l {sp(rho1):.2f} | r_l(T=1) {sp(r1):.2f} | r_l corrected {sp(rcorr):.2f}")
    lo, hi = res <= 2, res >= 4
    print(f"  low-resource (class<=2: {[langs[i] for i in np.where(lo)[0]]}) vs high (>=4): "
          f"naive dev {naive[lo].mean():.4f} vs {naive[hi].mean():.4f} (ratio {naive[lo].mean() / naive[hi].mean():.2f}); "
          f"true dev {true[lo].mean():.4f} vs {true[hi].mean():.4f} (ratio {true[lo].mean() / true[hi].mean():.2f}); "
          f"r_l(T=1) {r1[lo].mean():.3f} vs {r1[hi].mean():.3f}; r_l corr {rcorr[lo].mean():.3f} vs {rcorr[hi].mean():.3f}")
    out[name] = dict(langs=langs, naive=naive.tolist(), true=true.tolist(), rho1=rho1.tolist(), r1=r1.tolist(),
                     rcorr=rcorr.tolist(), human=hum.tolist(), S={k: v for k, v in S.items() if not isinstance(v, dict)})
json.dump(out, open(os.path.join(os.path.dirname(__file__), "../results/final/wide24.json"), "w"), indent=1)
