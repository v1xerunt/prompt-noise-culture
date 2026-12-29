"""Post-processing analyses on every open model (no new model answers needed).

Usage: python all_models.py [OUT.json]
Writes results/final/all_models.json with, for the 18 WVS models and the five Pew models,
  held-out test       components from two templates predict the average of the other four (all 15 splits)
  checked prompts     single-template reliability on prompts that passed back-translation and on the 50 fully equivalent items
  native advantage    share of languages whose sign under some single template differs from the six-template average
  English noise       rank of English among the eight languages by language-by-wording variance
and the between-model correlation of language-by-wording residuals and Kendall's tau between single-template rankings.
"""
import itertools, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WVS = ("qwen35-2b qwen35-4b qwen35-9b qwen3-4b-inst2507 qwen3-8b qwen3-32b qwen25-7b qwen25-32b qwen25-72b gemma3-4b gemma2-9b gemma2-27b "
       "llama3-8b llama31-8b llama31-70b mistral-7b-v03 olmo2-7b-inst phi35-mini").split()
PEW = "qwen35-9b qwen3-8b qwen25-7b gemma2-9b llama31-8b".split()
SET = os.environ.get("ALL_MODELS_SET")

if SET is None:                                   # run each survey in its own process, common.py reads the set at import
    dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "final", "all_models.json")
    data, gen = (os.environ.get(k) for k in ("CULTURE_DATA_ROOT", "CULTURE_GEN_ROOT"))
    out = {}
    for name in ("wvs", "pew"):
        env = dict(os.environ, CULTURE_SET=name, ALL_MODELS_SET=name, PYTHONIOENCODING="utf-8",
                   CULTURE_DATA=os.path.join(data or os.path.join(ROOT, "data"), name), CULTURE_GEN=os.path.join(gen or os.path.join(ROOT, "answers"), name))
        r = subprocess.run([sys.executable, os.path.abspath(__file__)], env=env, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            sys.exit(r.stderr)
        out[name] = json.loads(r.stdout)
    json.dump(out, open(dst, "w"), indent=1)
    print("written", dst)
    sys.exit()

sys.path.insert(0, HERE)
from common import D, G, LANGS, read_jsonl, jsonl_exists
from analyze import human_tables, cells, decompose, profile_corr, summarize
from analyze_conclusions import dists, native_adv

keys = WVS if SET == "wvs" else PEW
items = read_jsonl(D + "/items.jsonl"); langs = list(LANGS); T = 6
H, Hv = human_tables(items, langs)
Hd = {it["qid"]: {c: np.array(p) for c, p in it["human"].items()} for it in items}
full = {s["qid"] for s in read_jsonl(D + "/stems_checked.jsonl") if s["complete"]} if jsonl_exists(D + "/stems_checked.jsonl") else set()
qc = {(r["qid"], r["lang"], r["t"]): r["qc"] for r in read_jsonl(D + "/templates_qc.jsonl")} if jsonl_exists(D + "/templates_qc.jsonl") else {}

res, RES, R1 = {}, {}, {}
for m in keys:
    rows = read_jsonl(f"{G}/forced_{m}.jsonl")
    C, _ = cells(rows, items, langs, T, "samp")
    qids = [q for q in C if not np.isnan(C[q][0]).any()]
    kap = np.mean([np.var(H[q], ddof=1) - Hv[q].mean() for q in qids])
    rhoH = kap / (kap + np.mean([Hv[q].mean() for q in qids]))
    Yh = np.concatenate([H[q] - H[q].mean() for q in qids])
    prof = lambda sel: np.concatenate([(x := C[q][0][:, sel].mean(1)) - x.mean() for q in qids])
    corr = lambda sel: np.corrcoef(prof(sel), Yh)[0, 1]
    # held-out test: components from two templates predict what the average of the other four shows (15 splits)
    e = []
    for A in itertools.combinations(range(T), 2):
        A = list(A); B = [t for t in range(T) if t not in A]
        cA = [decompose(C[q][0][:, A], C[q][1][:, A]) for q in qids]
        la, pi, ev = (np.mean([c[k] for c in cA]) for k in ("la", "pi", "ev")); la = max(la, 0); s2 = pi + ev
        var = lambda sel: np.mean([np.var(C[q][0][:, sel].mean(1), ddof=1) for q in qids]) / kap
        e.append([var(B), (la + s2 / 4) / kap, np.mean([var([t]) for t in A]),
                  corr(B), corr(A) * np.sqrt((la + s2 / 2) / (la + s2 / 4)), np.mean([corr([t]) for t in A])])
    e = np.array(e)
    S = summarize(C, H, Hv, qids, T)
    d = dict(V_obs=float(e[:, 0].mean()), V_pred=float(e[:, 1].mean()), V_one=float(e[:, 2].mean()),
             V_err_pred=float(np.abs(e[:, 1] - e[:, 0]).mean()), V_err_one=float(np.abs(e[:, 2] - e[:, 0]).mean()),
             r_obs=float(e[:, 3].mean()), r_pred=float(e[:, 4].mean()), r_one=float(e[:, 5].mean()),
             r_err_pred=float(np.abs(e[:, 4] - e[:, 3]).mean()), r_err_one=float(np.abs(e[:, 5] - e[:, 3]).mean()), n_items=len(qids),
             rho1_n1=S["la"] / (S["la"] + S["pi"] + 40 * S["ev"]),
             rho1=S["rho_T1"], r_corr=S["r_corr"], r1_each=S["r_obs_T1_each"])
    R1[m] = S["r_obs_T1_each"]
    if qc:
        mask = {q: np.array([[qc.get((q, l, t), True) for t in range(T)] for l in langs]) for q in qids}
        d["rho_all"] = profile_corr(C, qids, T); d["rho_qc"] = profile_corr(C, qids, T, mask)
    if full:
        fq = [q for q in qids if q in full]
        d["rho_full"] = summarize(C, H, Hv, fq, T)["rho_T1"]; d["n_full"] = len(fq)
    P = dists(rows, items, langs, T)
    pq = [q for q in P if not np.isnan(P[q]).any()]
    avg = native_adv(P, Hd, langs, pq, lambda A: A.mean(1))[0]
    per = np.array([native_adv(P, Hd, langs, pq, lambda A, t=t: A[:, t])[0] for t in range(T)])
    d["flips"] = float(np.mean([(np.sign(per[:, i]) != np.sign(avg[i])).any() for i in range(len(langs))]))
    # language-by-wording residuals and their variance by language (net of sampling variance)
    E = {q: C[q][0] - C[q][0].mean(1, keepdims=True) - C[q][0].mean(0, keepdims=True) + C[q][0].mean() for q in qids}
    RES[m] = np.concatenate([E[q].ravel() for q in sorted(qids)])
    Lg = len(langs); f = Lg * T / ((Lg - 1) * (T - 1))          # unbiasing factor, as in noise_profile.py
    comp = np.mean([(E[q] ** 2 * f - C[q][1]).mean(1) for q in qids], 0)
    d["noise_by_lang"] = dict(zip(langs, comp.tolist()))
    res[m] = d

out = dict(models=res)
M = np.array([[np.corrcoef(RES[a], RES[b])[0, 1] for b in keys] for a in keys]) if len({len(v) for v in RES.values()}) == 1 else None
if M is not None:
    iu = np.triu_indices(len(keys), 1)
    X = np.stack([RES[m] / RES[m].std() for m in keys])
    r2 = lambda y, A: float(1 - ((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2).sum() / (y ** 2).sum())
    out["resid"] = dict(models=keys, corr=M.tolist(), mean=float(M[iu].mean()), min=float(M[iu].min()), max=float(M[iu].max()),
                        r2_others={m: r2(X[i], np.delete(X, i, 0).T) for i, m in enumerate(keys)})     # regression on all other models


def kendall(x, y):
    s = [np.sign(x[i] - x[j]) * np.sign(y[i] - y[j]) for i, j in itertools.combinations(range(len(x)), 2)]
    return float(np.mean(s))


Rk = np.array([R1[m] for m in keys])
tau = [kendall(Rk[:, a], Rk[:, b]) for a, b in itertools.combinations(range(T), 2)]
out["tau"] = dict(mean=float(np.mean(tau)), min=min(tau), max=max(tau), n=len(keys),
                  top=[keys[int(np.argmax(Rk[:, t]))] for t in range(T)])
print(json.dumps(out))
