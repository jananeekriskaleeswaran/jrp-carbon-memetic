"""Numerical checks around Proposition 1 and the decoder's omission of interior prices (Sections 4.1 and 5.1).
These are numerical observations on sampled instances, not a proof of the proposition.

 H1  Lemma 1 (monotonicity): for fixed (k, l), the decoded emissions E(x(q)) of the price-q problem never rise with q
     (x(q) computed by the decoder with c_b = c_s = q and K = 0), over 41 prices in [0.08, 0.12].
 H2  How often the hold condition E(x(c_b)) < K < E(x(c_s)) holds at the base allowance, in 100 random solutions
     of the five 10-item instances 111-115 (20 per instance). Reported, not asserted.
 H3  What the decoder loses when the hold regime does arise: for every sampled (k, l) with E(x(c_b)) < E(x(c_s)),
     K is set midway between them, so the hold condition holds by construction. The default decoder (prices c_s, c_b)
     is compared with the same decoder over 21 prices in [c_s, c_b]. Asserted: the objective gap is below 1e-6 (relative)
     in every case. Also reported: |E - K|/K.
Usage: python3 validate_hold_regime.py"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S

def decode_prices(inst, k, lvl, mu, prices, T0g=M.T0_GRID, refine=True):
    """mi_model.decode with an arbitrary list of candidate prices (decode uses prices = (c_s, c_b))"""
    r = inst["red"][np.arange(3), lvl]; T = T0g[:, None, None]*k[None, None, :]; ts = M.F_GRID[None, :, None]*T
    Sx, Q, Qp, X, SA = M.item_q(T, ts, inst["D0"], inst["lam"], inst["th"])
    ops = (inst["p"]*Sx - inst["c"]*Q - inst["h"]*X - inst["s"]*SA - inst["a"])/T
    Ei = ((1-r[0])*inst["ea"] + (1-r[2])*inst["ec"]*Q + (1-r[1])*inst["eh"]*X)/T; wq = inst["w"]*Qp; best = None
    for q in prices:
        for nu in M.NU_GRID:
            F = M.F_GRID[(ops - (q+mu)*Ei - nu*wq).argmax(1)]; pr, E, cap = M._evaluate(inst, k, lvl, T0g, F)
            obj = np.where(cap <= inst["W"]*(1+1e-9), pr - mu*E, -np.inf); i = int(np.argmax(obj))
            if np.isfinite(obj[i]) and (best is None or obj[i] > best[0]): best = (obj[i], i, pr[i], E[i])
    if best is None: return None
    if refine:
        i = best[1]; sub = decode_prices(inst, k, lvl, mu, prices, np.linspace(T0g[max(i-1, 0)], T0g[min(i+1, len(T0g)-1)], 17), False)
        if sub is not None and sub[0] >= best[0]: return sub
    return best

fails = []; rng = np.random.default_rng(20261224); qs = np.linspace(0.08, 0.12, 41)
viol, hold_base, n, gaps, devs = 0, 0, 0, [], []
for i in range(111, 116):
    inst = M.make_instance(10, i); P = S.Problem(inst, 10**9)
    for t in range(20):
        s = P.random_solution(rng); k, l = S.KSET[s[0]], s[1]; n += 1
        Eq = []
        for q in qs:
            J = dict(inst); J["cb"] = J["cs"] = q; J["K"] = 0.0; Eq.append(M.decode(J, k, l, 0.0)["E"])
        Eq = np.array(Eq); viol += int((np.diff(Eq) > 1e-9*Eq[:-1]).sum())
        Eb, Es = Eq[-1], Eq[0]                                    # x(c_b) at q = 0.12, x(c_s) at q = 0.08
        hold_base += int(Eb < inst["K"] < Es)
        if Es > Eb*(1 + 1e-9):                                    # construct a hold case
            J = dict(inst); J["K"] = 0.5*(Eb + Es)
            a = decode_prices(J, k, l, 0.0, (J["cs"], J["cb"])); b = decode_prices(J, k, l, 0.0, np.linspace(J["cs"], J["cb"], 21))
            gaps.append((b[0] - a[0])/abs(b[0])); devs.append((abs(a[3] - J["K"])/J["K"], abs(b[3] - J["K"])/J["K"]))
print(f"H1 monotonicity: {viol} rises of E(x(q)) over {n} solutions x 40 price steps"); (fails.append("H1") if viol else None)
print(f"H2 hold condition at the base allowance: {hold_base} of {n} solutions")
g = np.array(gaps); d = np.array(devs)
if len(g):
    print(f"H3 constructed hold cases: {len(g)}; decoder loses {100*g.mean():.4f}% of the objective on average, at most {100*g.max():.4f}%; "
          f"|E-K|/K: default decoder median {100*np.median(d[:, 0]):.2f}%, with interior prices median {100*np.median(d[:, 1]):.2f}%")
    (fails.append("H3") if g.max() > 1e-6 else None)
else: print("H3: no (k, l) with E(x(c_b)) < E(x(c_s)) in the sample"); fails.append("H3")
print("SUMMARY:", "H1 and H3 passed" if not fails else "FAILED: " + ", ".join(fails)); sys.exit(1 if fails else 0)
