"""Two numbers added in the final revision, recomputed from saved tables.
(1) Charged decoder calls beyond the common nominal budget, per method and instance set (Sections 5.4 and 6.6).
(2) Profit change from no price gap to a gap of 0.08, per instance and on average (Section 7.2 and the conclusions).
Usage: python3 analyse_revision_checks.py"""
import os, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); J = lambda f: os.path.join(HERE, f)
BUDGET = {"main": {5: 2000, 10: 3000, 20: 4000, 50: 5000}, "hard": {20: 4000, 50: 5000, 100: 6000, 200: 8000}}
for s in ("main", "hard"):
    d = pd.read_csv(J(f"mem_final_{s}_summary.csv"))
    d = d[~d.solver.isin(["decomposition", "enumerated"])].copy()
    d["over"] = [e - BUDGET[s][int(n)] for e, n in zip(d.evals_max, d.N)]
    print(f"{s} set, most calls over the nominal budget:", d.groupby("solver").over.max().clip(lower=0).to_dict())
g = pd.read_csv(J("audit_pricegap_fixed.csv")); m = g.groupby(["gap", "inst"]).profit.mean().unstack()
ch = (m.loc[0.08] / m.loc[0.0] - 1) * 100
print("price gap 0 -> 0.08, profit change by instance (%):", ch.round(3).to_dict())
print("mean change (%):", round(ch.mean(), 3), "| negative in every instance:", bool((ch < 0).all()))
