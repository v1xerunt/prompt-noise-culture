"""Main analysis for one or more answer files.
Usage: python analyze.py GEN.jsonl [GEN2.jsonl ...] [--stat samp|p1] [--boot 1000]
Per item: cell means over valid answers (unbalanced n handled by subtracting the mean within-cell sampling variance),
two-way (language x template) decomposition on cell means, human country effects from GlobalOpinionQA (WVS wave 7).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS, COUNTRY, read_jsonl, jsonl_exists

N_HUMAN = 1200  # approximate WVS-7 national sample size, for human sampling variance


def human_tables(items, langs):
    H, Hv = {}, {}
    for it in items:
        K = len(it["options"]); pos = np.arange(K) / (K - 1)
        m, v = [], []
        for l in langs:
            p = np.array(it["human"][COUNTRY[l]])
            mu = p @ pos; m.append(mu); v.append((p @ pos ** 2 - mu ** 2) / N_HUMAN)
        H[it["qid"]] = np.array(m); Hv[it["qid"]] = np.array(v)
    return H, Hv


def cells(rows, items, langs, T, stat):
    """Return per item: M (Lg,T) cell means, V (Lg,T) sampling variance of the mean, valid rate."""
    by = {(r["qid"], r["lang"], r["t"]): r for r in rows}
    out, invalid = {}, {l: [] for l in langs}
    for it in items:
        q = it["qid"]; K = len(it["options"])
        M = np.full((len(langs), T), np.nan); V = np.zeros_like(M)
        for i, l in enumerate(langs):
            for t in range(T):
                r = by.get((q, l, t))
                if r is None:
                    continue
                if stat == "p1":
                    p = np.array(r["p1"]); z = p.sum()
                    invalid[l].append(1 - z)
                    if z > 0.5:
                        M[i, t] = (p / z) @ (np.arange(K) / (K - 1))
                else:
                    a = np.array([x for x in r["ans"] if x is not None], float)
                    invalid[l].append(1 - len(a) / len(r["ans"]))
                    if len(a) >= 5:
                        a = (a - 1) / (K - 1); M[i, t] = a.mean(); V[i, t] = a.var(ddof=1) / len(a)
        out[q] = (M, V)
    return out, {l: float(np.mean(v)) for l, v in invalid.items()}


def decompose(M, V):
    """Two-way without replication on cell means; returns la, th, pi (net of sampling), e_mean (= mean V, i.e. s_e/n)."""
    Lg, T = M.shape
    g = M.mean(); ml = M.mean(1); mt = M.mean(0)
    ms_l = T * ((ml - g) ** 2).sum() / (Lg - 1)
    ms_t = Lg * ((mt - g) ** 2).sum() / (T - 1)
    ms_lt = ((M - ml[:, None] - mt[None] + g) ** 2).sum() / ((Lg - 1) * (T - 1))
    ev = V.mean()
    return dict(la=(ms_l - ms_lt) / T, th=(ms_t - ms_lt) / Lg, pi=ms_lt - ev, ev=ev)


def summarize(C, H, Hv, qids, T):
    comp = [decompose(*C[q]) for q in qids]
    S = {k: float(np.mean([c[k] for c in comp])) for k in ("la", "th", "pi", "ev")}
    kap = np.mean([np.var(H[q], ddof=1) - Hv[q].mean() for q in qids])
    hs = np.mean([Hv[q].mean() for q in qids])
    S["kappa"] = float(kap); S["rho_H"] = float(kap / (kap + hs))
    for TT in (1, 2, 4, 6, 12):
        S[f"rho_T{TT}"] = S["la"] / (S["la"] + S["pi"] / TT + S["ev"] / TT)  # ev already = s_e/n per cell
    S["H_true"] = S["la"] / kap
    S["H_obs_T1"] = (S["la"] + S["pi"] + S["ev"]) / kap
    # alignment correlations: per single template, and T-average
    def corr(x):
        X = np.concatenate([x[q] - x[q].mean() for q in qids]); Y = np.concatenate([H[q] - H[q].mean() for q in qids])
        return float(np.corrcoef(X, Y)[0, 1])
    r1 = [corr({q: C[q][0][:, t] for q in qids}) for t in range(T)]
    rT = corr({q: C[q][0].mean(1) for q in qids})
    S["r_obs_T1_each"] = r1; S["r_obs_T1_mean"] = float(np.mean(r1)); S["r_obs_T"] = rT
    S["r_pred_ratio"] = float(np.sqrt(S[f"rho_T{T}"] / S["rho_T1"])); S["r_emp_ratio"] = rT / S["r_obs_T1_mean"]
    S["r_corr"] = rT / np.sqrt(S[f"rho_T{T}"] * S["rho_H"])
    S["r_corr_from_T1"] = S["r_obs_T1_mean"] / np.sqrt(S["rho_T1"] * S["rho_H"])
    # homogenization read off each single template
    S["H_obs_T1_each"] = [float(np.mean([np.var(C[q][0][:, t], ddof=1) for q in qids]) / kap) for t in range(T)]
    return S


def profile_corr(C, qids, T, mask=None):
    """rho(T=1) as a test-retest correlation: language-deviation profiles of an item under template t vs t' (t != t'),
    pooled over items, averaged over template pairs. Covariance and variance terms are pooled separately so that
    the ratio estimates s_la / (s_la + s_pi + s_e/n). mask[q] (Lg, T) bool drops failing cells (QC)."""
    num = den = 0.0
    for t in range(T):
        for u in range(t + 1, T):
            for q in qids:
                M = C[q][0]
                ok = ~np.isnan(M[:, t]) & ~np.isnan(M[:, u])
                if mask is not None:
                    ok &= mask[q][:, t] & mask[q][:, u]
                if ok.sum() < 3:
                    continue
                x = M[ok, t] - M[ok, t].mean(); y = M[ok, u] - M[ok, u].mean()
                num += (x * y).sum(); den += 0.5 * ((x ** 2).sum() + (y ** 2).sum())
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gens", nargs="+"); ap.add_argument("--stat", default="samp", choices=["samp", "p1"])
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--T", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--items", default="all", choices=["all", "complete"])
    a = ap.parse_args()
    items = read_jsonl(D + "/items.jsonl"); langs = list(LANGS)
    if a.items == "complete":  # every paraphrase passed the rule filter and the judge
        ok = {s["qid"] for s in read_jsonl(D + "/stems_checked.jsonl") if s["complete"]}
        items = [it for it in items if it["qid"] in ok]
    tm = read_jsonl(D + "/templates.jsonl") if jsonl_exists(D + "/templates.jsonl") else []
    bad = {(r["qid"], r["lang"], r["t"]) for r in tm if not (r.get("equiv", True) and r.get("nums_ok", True))}
    H, Hv = human_tables(items, langs)
    qc = {}
    if jsonl_exists(D + "/templates_qc.jsonl"):
        qc = {(r["qid"], r["lang"], r["t"]): r["qc"] for r in read_jsonl(D + "/templates_qc.jsonl")}
    res = {}
    for g in a.gens:
        rows = [r for r in read_jsonl(g)]
        C, inv = cells(rows, items, langs, a.T, a.stat)
        qids = [q for q in C if not np.isnan(C[q][0]).any()]
        S = summarize(C, H, Hv, qids, a.T)
        rng = np.random.default_rng(0); B = []
        for _ in range(a.boot):
            qb = list(rng.choice(qids, len(qids)))
            b = summarize(C, H, Hv, qb, a.T); B.append([b["rho_T1"], b["H_obs_T1"], b["H_true"], b["r_obs_T1_mean"], b["r_corr"]])
        B = np.array(B) if B else np.full((1, 5), np.nan)
        S["ci"] = {k: [float(np.nanpercentile(B[:, j], 2.5)), float(np.nanpercentile(B[:, j], 97.5))]
                   for j, k in enumerate(["rho_T1", "H_obs_T1", "H_true", "r_obs_T1_mean", "r_corr"])}
        S["n_items"] = len(qids); S["invalid"] = inv; S["n_bad_templates"] = len(bad)
        S["rho_retest"] = profile_corr(C, qids, a.T)
        if qc:
            mask = {q: np.array([[qc.get((q, l, t), True) for t in range(a.T)] for l in langs]) for q in qids}
            S["rho_retest_qc"] = profile_corr(C, qids, a.T, mask)
        name = os.path.basename(g).replace(".jsonl", "")
        res[name] = S
        f = lambda x: f"{x:.3f}"
        print(f"== {name} [{a.stat}] items={len(qids)} invalid={ {l: round(v, 3) for l, v in inv.items()} }")
        print(f"  components: lang {f(S['la'])}  tmpl {f(S['th'])}  lang x tmpl {f(S['pi'])}  sampling/n {f(S['ev'])}  human country {f(S['kappa'])}")
        print(f"  rho(T=1) {f(S['rho_T1'])} CI {S['ci']['rho_T1']}  rho(T=4) {f(S['rho_T4'])}  rho(T=6) {f(S['rho_T6'])}  rho_H {f(S['rho_H'])}")
        print(f"  homogenization H: T=1 reading {f(S['H_obs_T1'])} (each template {[round(x, 3) for x in S['H_obs_T1_each']]})  corrected {f(S['H_true'])} CI {S['ci']['H_true']}")
        print(f"  alignment r: T=1 each {[round(x, 3) for x in S['r_obs_T1_each']]}  T=6 avg {f(S['r_obs_T'])}  corrected {f(S['r_corr'])} (from T=1: {f(S['r_corr_from_T1'])})")
        print(f"  test-retest rho(T=1): all cells {S['rho_retest']:.3f}   QC-passing cells only {S.get('rho_retest_qc', float('nan')):.3f}")
        print(f"  r(6)/r(1): predicted {f(S['r_pred_ratio'])} empirical {f(S['r_emp_ratio'])}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
