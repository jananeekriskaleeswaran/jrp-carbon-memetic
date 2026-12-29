"""Calibration robustness (Section 7.1): technology costs (KAPPA) scaled by 0.7-1.3; profit-maximising technology choice
at allowances 0.70 and 1.15 of baseline emissions, under unequal and equal permit prices.
Writes calibration_sensitivity.csv. Usage: python3 calibration_sensitivity.py"""
import sys, os, itertools, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M
BASE = M.KAPPA.copy(); rows = []
for scale in [0.7, 0.85, 1.0, 1.15, 1.3]:
    M.KAPPA = BASE * scale
    for iseed in [111, 112, 113, 114, 115]:
        I = M.make_instance(10, iseed); k = np.ones(10, int)
        L = [np.array(l) for l in itertools.product(range(5), repeat=3) if M.budget_ok(I, np.array(l))]
        E0 = M.decode(I, k, np.zeros(3, int), 0.0)["E"]
        for prices in [(0.12, 0.08), (0.10, 0.10)]:
            out = {}
            for kf in [0.70, 1.15]:
                J = dict(I); J["cb"], J["cs"] = prices; J["K"] = kf * E0
                out[kf] = max((M.decode(J, k, l, 0.0) | {"l": l} for l in L), key=lambda r: r["profit"])
            rows.append(dict(scale=scale, inst=iseed, prices=f"{prices[0]}/{prices[1]}",
                             tech_change=100 * (out[1.15]["G"] / out[0.70]["G"] - 1) if out[0.70]["G"] > 0 else np.nan,
                             E_change=100 * (out[1.15]["E"] / out[0.70]["E"] - 1), tech_lo=out[0.70]["G"],
                             l_lo=tuple(int(x) for x in out[0.70]["l"]), l_hi=tuple(int(x) for x in out[1.15]["l"])))
M.KAPPA = BASE
pd.DataFrame(rows).to_csv(os.path.join(HERE, "calibration_sensitivity.csv"), index=False)
print("calibration_sensitivity.csv written")
