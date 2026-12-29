"""D-study curves: for every subset of T templates (T = 1..6), average the subset's cells and read off
the two headline statistics a T-template study would report; compare with the theory curves
    H_obs(T) = (s_la + (s_pi + ev)/T) / s_kappa,      r_obs(T) = r_true * sqrt(rho(T) rho_H).
For the templates the components are estimated from, both curves follow from averaging and are not a test of the model.
Prediction for templates that were not used in estimation is in all_models.py.
Usage: python dstudy.py GEN.jsonl [...] [--items complete] [--plot out.png]
"""
import argparse, itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS, read_jsonl
from analyze import human_tables, cells, decompose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gens", nargs="+"); ap.add_argument("--T", type=int, default=6)
    ap.add_argument("--items", default="all", choices=["all", "complete"])
    ap.add_argument("--plot", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    items = read_jsonl(D + "/items.jsonl")
    if a.items == "complete":
        ok = {s["qid"] for s in read_jsonl(D + "/stems_checked.jsonl") if s["complete"]}
        items = [it for it in items if it["qid"] in ok]
    langs = list(LANGS); H, Hv = human_tables(items, langs)
    res = {}
    for g in a.gens:
        C, _ = cells(read_jsonl(g), items, langs, a.T, "samp")
        qids = [q for q in C if not np.isnan(C[q][0]).any()]
        comp = [decompose(*C[q]) for q in qids]
        la, pi, ev = (np.mean([c[k] for c in comp]) for k in ("la", "pi", "ev"))
        kap = np.mean([np.var(H[q], ddof=1) - Hv[q].mean() for q in qids])
        rhoH = kap / (kap + np.mean([Hv[q].mean() for q in qids]))
        Yh = np.concatenate([H[q] - H[q].mean() for q in qids])
        emp = {}
        for T in range(1, a.T + 1):
            hs, rs = [], []
            for sub in itertools.combinations(range(a.T), T):
                X = {q: C[q][0][:, list(sub)].mean(1) for q in qids}
                hs.append(np.mean([np.var(X[q], ddof=1) for q in qids]) / kap)
                Xv = np.concatenate([X[q] - X[q].mean() for q in qids])
                rs.append(np.corrcoef(Xv, Yh)[0, 1])
            emp[T] = dict(H_mean=float(np.mean(hs)), H_min=float(np.min(hs)), H_max=float(np.max(hs)),
                          r_mean=float(np.mean(rs)), r_min=float(np.min(rs)), r_max=float(np.max(rs)))
        rho = lambda T: la / (la + (pi + ev) / T)
        r_true = emp[a.T]["r_mean"] / np.sqrt(rho(a.T) * rhoH)
        theory = {T: dict(H=float((la + (pi + ev) / T) / kap), r=float(r_true * np.sqrt(rho(T) * rhoH))) for T in emp}
        name = os.path.basename(g).replace(".jsonl", "")
        res[name] = dict(emp=emp, theory=theory, H_true=float(la / kap), r_true=float(r_true), rho1=float(rho(1)),
                         T_for_rho80=float(4 * (pi + ev) / la) if la > 0 else None, n_items=len(qids))
        print(f"== {name} items={len(qids)}  H_true {la / kap:.3f}  r_true {r_true:.3f}  T needed for rho=0.8: {4 * (pi + ev) / la:.1f}")
        for T in emp:
            e, t = emp[T], theory[T]
            print(f"  T={T}: H emp {e['H_mean']:.3f} [{e['H_min']:.3f},{e['H_max']:.3f}] theory {t['H']:.3f} | "
                  f"r emp {e['r_mean']:.3f} [{e['r_min']:.3f},{e['r_max']:.3f}] theory {t['r']:.3f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        for k, (name, R) in enumerate(res.items()):
            Ts = sorted(int(T) for T in R["emp"]); col = f"C{k}"
            for j, (key, tk, true) in enumerate([("H", "H", R["H_true"]), ("r", "r", R["r_true"])]):
                m = [R["emp"][T][f"{key}_mean"] for T in Ts]
                lo = [R["emp"][T][f"{key}_min"] for T in Ts]; hi = [R["emp"][T][f"{key}_max"] for T in Ts]
                ax[j].fill_between(Ts, lo, hi, color=col, alpha=0.15)
                ax[j].plot(Ts, m, "o", color=col, label=name if j == 0 else None)
                Tf = np.linspace(1, 30, 200)
                la_ = R["H_true"]
                th = [(R["theory"][1]["H"] - la_) / T + la_ for T in Tf] if key == "H" else \
                     [R["r_true"] * np.sqrt(R["rho1"] / (R["rho1"] + (1 - R["rho1"]) / T)) for T in Tf]
                ax[j].plot(Tf, th, "-", color=col, lw=1)
                ax[j].axhline(true, color=col, ls=":", lw=1)
        ax[0].set(xscale="log", xlabel="templates per language T", ylabel="homogenization reading  Var_lang / Var_country", title="inflated by template noise")
        ax[1].set(xscale="log", xlabel="templates per language T", ylabel="alignment r (model lang vs human country)", title="attenuated by template noise")
        ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(a.plot, dpi=200)
        print("saved", a.plot)


if __name__ == "__main__":
    main()
