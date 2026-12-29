"""Single-item validations (Sections 4.2, 5.1, 6.6). Self-contained: numpy and mi_model.py only.

Inputs, from Li, Chamchang, Sompong & Niu (2026), AIMS Mathematics 11(9): 29285-29311, Section 6 (p. 29300):
D0 = 1000, A = 100, p = 15, c = 8, h = 1, s = 1, lambda = 0.2, theta = 0.23, carbon price 0.1 $/kg,
e_c = 5 kg/unit, e_h = 2.5 kg/unit-year, e_A = 250 kg/order, cap E = 6,500 kg per cycle.
Their Table 2 (Model 1, with cap-and-trade): T = 1.6646, Q = 2431.97, TP = 6997.38, CE = 17375.53 (CE/T = 10438.47).
Checks
 V1  Li's per-cycle optimum, recomputed from our formulas (scalar search), matches Table 2 to its printed precision.
 V2  Table 5 rows (per-year objective; per-cycle allowance; annual allowance; x1.5; no carbon).
 V3  Threshold of Section 4.2: per-cycle cap makes profit per year unbounded iff c*E > A + c*e_A, i.e. E > 1,250 kg.
 V4  The grid decoder (mi_model.decode) vs a continuous optimum of the same objective, four single-item cases:
     gap <= 0.0001% (relative 1e-6), the claim of Section 5.1.
Usage: python3 validate_single_item.py   (prints PASS/FAIL per check; exits 1 on any failure)"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M
D0, A, p, c, h, s, lam, th, ce, ec, eh, eA, Ecyc = 1000, 100, 15, 8, 1, 1, 0.2, 0.23, 0.1, 5, 2.5, 250, 6500
fails = []
def check(name, ok, detail): print(("PASS " if ok else "FAIL ") + name + ": " + detail); (None if ok else fails.append(name))
def golden(f, a, b, tol=1e-10):                      # maximise a unimodal f on [a, b]
    g = (5**0.5 - 1)/2; x1, x2 = b - g*(b - a), a + g*(b - a); f1, f2 = f(x1), f(x2)
    while b - a > tol:
        if f1 < f2: a, x1, f1 = x1, x2, f2; x2 = a + g*(b - a); f2 = f(x2)
        else: b, x2, f2 = x2, x1, f1; x1 = b - g*(b - a); f1 = f(x1)
    return (a + b)/2
def best(f, lo, hi):                                  # dense scan, then golden search around the best point
    T = np.geomspace(lo, hi, 4001); v = np.array([f(t) for t in T]); i = int(v.argmax())
    return golden(f, T[max(i-1, 0)], T[min(i+1, len(T)-1)])
def m1(T):                                            # no shortage: S, Q, X per cycle (our Section 3.2 with f = 1)
    S, Q, Qp, X, B = M.item_q(np.array(T), np.array(T), D0, lam, th); return float(S), float(Q), float(X)
def cyc_profit(T, price=ce):                          # Li's profit per cycle before the cap credit
    S, Q, X = m1(T); CE = eA + ec*Q + eh*X; return p*S - A - c*Q - h*X - price*CE, CE
# V1
T1 = best(lambda T: cyc_profit(T)[0] + ce*Ecyc, 0.05, 8); TP1, CE1 = cyc_profit(T1); TP1 += ce*Ecyc; Q1 = m1(T1)[1]
check("V1 Li Table 2", abs(T1 - 1.6646) <= 5e-5 and abs(TP1 - 6997.38) <= 5e-3 and abs(Q1 - 2431.97) <= 5e-3 and abs(CE1 - 17375.53) <= 5e-3,
      f"T={T1:.5f} Q={Q1:.3f} TP={TP1:.3f} CE={CE1:.3f} (printed 1.6646, 2431.97, 6997.38, 17375.53)")
# V2  Table 5
li_rate, li_E = TP1/T1, CE1/T1
check("V2a Li row", abs(li_rate - 4203.7) <= 0.05 and abs(li_E - 10438.5) <= 0.05, f"profit/yr={li_rate:.2f} E/yr={li_E:.2f}")
pc = {t: (cyc_profit(t)[0] + ce*Ecyc)/t for t in (0.1, 0.01, 0.001)}; Epc = cyc_profit(0.001)[1]/0.001
check("V2b per-cycle allowance", abs(pc[0.001] - 531499.0) <= 0.5 and pc[0.1] < pc[0.01] < pc[0.001] and abs(Epc - 255002) <= 0.5,
      f"profit/yr at T=0.1, 0.01, 0.001: {pc[0.1]:.1f}, {pc[0.01]:.1f}, {pc[0.001]:.1f}; E/yr at 0.001 = {Epc:.1f}")
K = Ecyc/1.6646
for lab, Kx, price, want in [("annual allowance", K, ce, (0.3285, 6164.0, 6571.5)), ("allowance x1.5", 1.5*K, ce, (0.3285, 6359.2, 6571.5)),
                             ("no carbon", 0.0, 0.0, (0.3334, 6430.7, 6573.2))]:
    f = lambda T: cyc_profit(T, price)[0]/T + price*Kx; T = best(f, 0.02, 8); E = cyc_profit(T, price)[1]/T
    check("V2 " + lab, abs(T - want[0]) <= 5e-5 and abs(f(T) - want[1]) <= 0.05 and abs(E - want[2]) <= 0.05, f"T={T:.4f} profit/yr={f(T):.2f} E/yr={E:.2f}")
check("V2 K", abs(K - 3904.84) <= 0.005, f"K = 6500/1.6646 = {K:.2f} (the manuscript printed 3,904.9 and 5,857.4 for x1.5; correct values 3,904.8 and {1.5*K:.1f})")
# V3  threshold: the constant per cycle is c*E - A - c*e_A
thr = A/ce + eA
check("V3 threshold", abs(thr - 1250) < 1e-9 and (ce*Ecyc - A - ce*eA) > 0, f"E threshold = A/c + e_A = {thr:.0f} kg; Li's E = 6500 is above it (constant {ce*Ecyc - A - ce*eA:.0f} per cycle)")
# V4  decoder vs continuous optimum, same objective (mi_model._evaluate)
def li_inst(price, Kx):
    one = lambda v: np.array([float(v)])
    return dict(N=1, A0=float(A), eA0=float(eA), cb=price, cs=price, red=np.zeros((3, 1)), cost=np.zeros((3, 1)), Gmax=0, W=np.inf, K=Kx,
                D0=one(D0), lam=one(lam), th=one(th), p=one(p), c=one(c), h=one(h), s=one(s), a=one(0), ea=one(0), ec=one(ec), eh=one(eh), w=one(1))
k1, l0 = np.array([1]), np.zeros(3, int); worst = 0.0; lines = []
for name, price, Kx, Fg in [("M1 cap-trade", ce, 3904.84, np.array([1.0])), ("M2 cap-trade", ce, 3904.84, None),
                            ("M2 no carbon", 0.0, 0.0, None), ("M1 no carbon", 0.0, 0.0, np.array([1.0]))]:
    I = li_inst(price, Kx); r = M.decode(I, k1, l0, 0.0, F_grid=Fg)
    val = lambda T, f: float(M._evaluate(I, k1, l0, np.array([T]), np.array([[f]]))[0][0])
    if Fg is not None: T = best(lambda T: val(T, 1.0), 0.02, 8); ex = val(T, 1.0)
    else:                                              # profit is maximised over f for each T (inner search), then over T
        inner = lambda T: val(T, golden(lambda f: val(T, f), 0.5, 1.0, 1e-10))
        T = best(inner, 0.02, 8); ex = inner(T)
    gap = (ex - r["profit"])/abs(ex); worst = max(worst, gap); lines.append(f"{name}: decoder {r['profit']:.3f}, continuous {ex:.3f}, gap {100*gap:.5f}%")
check("V4 decoder within 0.0001%", worst <= 1e-6, "; ".join(lines))
print("SUMMARY:", "all checks passed" if not fails else "FAILED: " + ", ".join(fails)); sys.exit(1 if fails else 0)
