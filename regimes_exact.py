"""Exact trading regimes (Section 7.1, Figure 1): five 10-item instances, every item ordered each base cycle (k = 1).
For each allowance level K_rel (share of baseline emissions, step 0.025) every budget-feasible technology combination (95-100)
is decoded and the profit-maximising one kept, under unequal (buy 0.12, sell 0.08 $/kg) and equal (0.10 $/kg) prices.
Writes regimes_exact.csv. Usage: python3 regimes_exact.py"""
import sys, os, itertools, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M
rows = []
for iseed in [111, 112, 113, 114, 115]:
    I = M.make_instance(10, iseed); k = np.ones(10, int)
    L = [np.array(l) for l in itertools.product(range(5), repeat=3) if M.budget_ok(I, np.array(l))]
    E0 = M.decode(I, k, np.zeros(3, int), 0.0)["E"]
    for prices in [(0.12, 0.08), (0.10, 0.10)]:
        for kf in np.round(np.arange(0.70, 1.151, 0.025), 3):
            J = dict(I); J["cb"], J["cs"] = prices; J["K"] = kf * E0
            res = [M.decode(J, k, l, 0.0) | {"l": l} for l in L]
            b = max(res, key=lambda r: r["profit"])
            rows.append(dict(inst=iseed, prices=f"{prices[0]}/{prices[1]}", K_rel=kf, E_rel=b["E"] / E0, tech=b["G"], profit=b["profit"],
                             regime="buyer" if b["E"] > J["K"] * (1 + 1e-6) else ("seller" if b["E"] < J["K"] * (1 - 1e-6) else "hold"),
                             l=tuple(int(x) for x in b["l"])))
pd.DataFrame(rows).to_csv(os.path.join(HERE, "regimes_exact.csv"), index=False)
print("regimes_exact.csv written")
