"""Two gap-filling low-level heuristics derived from the model (added 25 Dec 2026, fixed before any test).
G1 slope-price move: the archive's largest gap gives a carbon price at which its two end points are equally good
   (profit given up per kg avoided). Technology is reset to the levels that pay at that price (buying or selling
   price of the end point plus the slope), and every item re-chooses its (k, f) by the Lagrangian rule at the
   exact (continuous) slope; the decoded solution carries the nearest grid weight. Counts as one evaluation.
G2 emission-target move: target the gap's midpoint emissions and bisect on a continuous emissions weight for the
   item best response whose emissions reach it, with technology fixed at one end's levels. Valid because emissions
   do not rise with the carbon price (Lemma 1). Six bisection steps, each counted as one evaluation."""
import numpy as np, mi_model as M, mi_solvers as S, mi_solvers2 as S2
def _gap(P, rng):
    A = P.archive
    if A is None or len(A.F) < 2: return None
    F = np.array(A.F); o = np.argsort(F[:, 1]); Fs = F[o]; span = np.maximum(Fs.max(0) - Fs.min(0), 1e-12)
    i = int(np.argmax(np.hypot(*(np.diff(Fs, axis=0)/span).T)))
    slope = abs((Fs[i+1, 0] - Fs[i, 0])/max(Fs[i+1, 1] - Fs[i, 1], 1e-12))
    return A, o, Fs, i, slope
def _response(P, lvl, mu):
    P.evals += 1; inst = P.I; best = None
    for q in (inst["cs"], inst["cb"]):
        for nu in S2.NUG:
            prof, E, cap, j = S2.lagrangian_choice(inst, P.tab, lvl, mu, q, nu)
            obj = np.where(cap <= inst["W"]*(1+1e-9), prof - mu*E, -np.inf); i = int(np.argmax(obj))
            if np.isfinite(obj[i]) and (best is None or obj[i] > best[0]): best = (obj[i], j[i] // S2.nF, E[i])
    return best
def _tech_at(base, P, price):
    r = P.get(base); lvl = base[1].copy(); inst = P.I
    if r is None or not r["feasible"]: return lvl
    Ej = M.source_emissions(inst, S.KSET[base[0]], base[1], r["T0"], r["F"])
    for j in range(3):
        l = 0
        while l < S.NL-1 and (inst["cost"][j, l+1]-inst["cost"][j, l]) <= price*(inst["red"][j, l+1]-inst["red"][j, l])*Ej[j]: l += 1
        lvl[j] = l
    return P.repair((base[0], lvl, base[2]))[1]
def G1_slope_price(s, P, rng):
    g = _gap(P, rng)
    if g is None: return S.L10_mu_up(s, P, rng)
    A, o, Fs, i, slope = g; base = A.S[o[i if rng.random() < 0.5 else i+1]]
    r = P.get(base); q = (P.I["cb"] if (r is not None and r["feasible"] and r["E"] > P.I["K"]) else P.I["cs"])
    lvl = _tech_at(base, P, q + slope); b = _response(P, lvl, slope)
    c = (base[0].copy(), lvl, int(np.argmin(np.abs(S.MUS - slope))))
    if b is not None: c[0][:] = b[1]
    return c
def G2_emission_target(s, P, rng):
    g = _gap(P, rng)
    if g is None: return S.L11_mu_dn(s, P, rng)
    A, o, Fs, i, slope = g; target = 0.5*(Fs[i, 1] + Fs[i+1, 1]); base = A.S[o[i]]
    lo, hi = 0.0, max(4.0*slope, 0.1); best = None
    for _ in range(6):
        mu = 0.5*(lo + hi); b = _response(P, base[1], mu)
        if b is None: hi = mu; continue
        if best is None or abs(b[2] - target) < abs(best[0][2] - target): best = (b, mu)
        if b[2] > target: lo = mu
        else: hi = mu
    c = (base[0].copy(), base[1].copy(), int(base[2]))
    if best is not None: c[0][:] = best[0][1]; c = (c[0], c[1], int(np.argmin(np.abs(S.MUS - best[1]))))
    return c
