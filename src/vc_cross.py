"""Crossed random-effects decomposition of language x template survey answers (generalizability theory).

Per item q, cell (l, t) has n replicate answers a (normalized scale position in [0, 1]):
    a_lts = m + lambda_l + theta_t + pi_lt + eps_lts
Balanced two-way ANOVA with replication; method-of-moments (unbiased) estimates:
    s_e  = MS_E
    s_pi = (MS_LT - MS_E) / n
    s_la = (MS_L - MS_LT) / (n T)
    s_th = (MS_T - MS_LT) / (n Lg)
Cross-language variance of the T-template, n-sample cell means then has expectation
    s_la + s_pi / T + s_e / (T n)                (theta_t cancels when all languages share template t)
and the reliability of the language effect is rho(T, n) = s_la / (s_la + s_pi/T + s_e/(T n)).
Cell inputs may also be exact expectations (eps = 0): pass n = 1 and per-cell means; then s_e is not identifiable
and is folded into s_pi (fine for p1 / exact statistics, where it is 0).
"""
import numpy as np


def anova2(Y):
    """Y: (Lg, T, n) array (balanced). Returns dict of variance components (can be negative)."""
    Lg, T, n = Y.shape
    g = Y.mean()
    ml = Y.mean((1, 2)); mt = Y.mean((0, 2)); mc = Y.mean(2)
    ss_l = n * T * ((ml - g) ** 2).sum()
    ss_t = n * Lg * ((mt - g) ** 2).sum()
    ss_lt = n * ((mc - ml[:, None] - mt[None, :] + g) ** 2).sum()
    ms_l = ss_l / (Lg - 1); ms_t = ss_t / (T - 1); ms_lt = ss_lt / ((Lg - 1) * (T - 1))
    if n > 1:
        ms_e = ((Y - mc[..., None]) ** 2).sum() / (Lg * T * (n - 1))
    else:
        ms_e = 0.0
    return dict(la=(ms_l - ms_lt) / (n * T), th=(ms_t - ms_lt) / (n * Lg), pi=(ms_lt - ms_e) / n, e=ms_e, n=n, T=T, Lg=Lg)


def rho(c, T=1, n=None):
    n = c["n"] if n is None else n
    d = c["la"] + c["pi"] / T + c["e"] / (T * n)
    return c["la"] / d if d > 0 else np.nan


def pooled(cs):
    """Average components over items (each unbiased -> average unbiased)."""
    return {k: float(np.mean([c[k] for c in cs])) for k in ("la", "th", "pi", "e")} | {"n": cs[0]["n"], "T": cs[0]["T"], "Lg": cs[0]["Lg"]}


def obs_var_lang(c, T=1, n=None):
    n = c["n"] if n is None else n
    return c["la"] + c["pi"] / T + c["e"] / (T * n)


def simulate(Q=60, Lg=8, T=6, n=40, s_la=0.004, s_th=0.01, s_pi=0.01, p_sd=None, seed=0):
    """Synthetic check of unbiasedness."""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(Q):
        la = r.normal(0, np.sqrt(s_la), Lg); th = r.normal(0, np.sqrt(s_th), T); pi = r.normal(0, np.sqrt(s_pi), (Lg, T))
        mu = 0.5 + la[:, None] + th[None] + pi
        Y = mu[..., None] + r.normal(0, 0.25, (Lg, T, n))
        out.append(anova2(Y))
    return pooled(out)


if __name__ == "__main__":
    for s in range(3):
        print({k: round(v, 5) if isinstance(v, float) else v for k, v in simulate(seed=s).items()}, "truth la .004 th .01 pi .01 e .0625")
