"""Section 7 managerial tables, corrected (replaces the managerial block of analyse_final.py).

Emissions are expressed as a share of the instance's Section 6.1 baseline: the decoded emissions of the policy with every
item ordered each base cycle, no technology, no capacity limit and zero allowance, at the base prices (0.12 / 0.08).
make_instance sets K = K_frac x that baseline, so the baseline is K / K_frac and is the same at every level of a lever.

Inputs (in runs/):
  fin_man_allowance_unequal_*  hybrid, 2,000 calls, 5 instances x 3 runs, K_frac 0.6-1.2         (Section 7.1, last paragraph)
  fin_man_tech_budget_*        same, budget_frac 0-1, K_frac 0.8                                 (Section 7.2)
  fin_man_capacity_*           same, cap_frac 0.5-1, K_frac 0.8                                  (Section 7.2)
  audit_pricegap_*             one-at-a-time rerun (audit_pricegap_fixed.py), K_frac 0.9          (Section 7.2)
The old fin_man_price_gap_* runs are NOT used: make_instance recalibrated K, W and technology costs at each gap's prices.
Writes managerial_corrected_runs.csv and managerial_corrected_summary.csv. Usage: python3 analyse_managerial_corrected.py"""
import os, sys, glob, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import mi_model as M

def load(pattern, prefix, kfrac):
    rows = []
    for f in sorted(glob.glob(pattern)):
        z = np.load(f); val, inst, seed = os.path.basename(f)[len(prefix):-4].rsplit("_", 2)
        rows.append(dict(value=float(val), inst=int(inst[1:]), seed=int(seed[1:]), profit=float(z["best_profit"]),
                         E=float(z["best_E"]), minE=float(z["min_E"]), K=float(z["K"]), tech=float(z["G"]),
                         seller=float(z["best_E"] < z["K"]), kfrac=kfrac(float(val))))
    d = pd.DataFrame(rows); d["E_base"] = d.K/d.kfrac; return d

sets = {"allowance_unequal": load("runs/fin_man_allowance_unequal_*.npz", "fin_man_allowance_unequal_", lambda v: v),
        "tech_budget": load("runs/fin_man_tech_budget_*.npz", "fin_man_tech_budget_", lambda v: 0.8),
        "capacity": load("runs/fin_man_capacity_*.npz", "fin_man_capacity_", lambda v: 0.8),
        "price_gap": load("runs/audit_pricegap_*.npz", "audit_pricegap_", lambda v: 0.9)}
base = {"allowance_unequal": 0.8, "tech_budget": 0.6, "capacity": 0.7, "price_gap": 0.04}
out, allruns = [], []
for exp, d in sets.items():
    d = d.assign(exp=exp); allruns.append(d)
    g = d.groupby(["value", "inst"]).agg(profit=("profit", "mean"), E=("E", "mean"), minE=("minE", "mean"), tech=("tech", "mean"),
                                        seller=("seller", "mean"), E_base=("E_base", "first")).reset_index()
    pb = g[g.value == base[exp]].set_index("inst").profit
    g["profit_rel"] = g.profit/g.inst.map(pb); g["E_pct"] = 100*g.E/g.E_base; g["minE_pct"] = 100*g.minE/g.E_base
    s = g.groupby("value").agg(profit_rel=("profit_rel", "mean"), E_pct=("E_pct", "mean"), minE_pct=("minE_pct", "mean"),
                               tech=("tech", "mean"), seller=("seller", "mean"), n_inst=("inst", "nunique")).reset_index()
    s["runs"] = d.groupby("value").size().values; s.insert(0, "exp", exp); out.append(s)
S = pd.concat(out, ignore_index=True); pd.concat(allruns).to_csv("managerial_corrected_runs.csv", index=False)
S.round(4).to_csv("managerial_corrected_summary.csv", index=False)
print(S.round(4).to_string())

# ---- checks: the setting is what the manuscript says it is
pg = sets["price_gap"]
assert len(pg) == 75 and pg.groupby("value").size().eq(15).all(), "price-gap rerun must have 5 gaps x 5 instances x 3 runs"
assert pg.groupby("inst").K.nunique().eq(1).all(), "allowance must be the same at every gap"
for i in sorted(pg.inst.unique()):                       # W, technology costs and budget are set at the base prices only
    I = M.make_instance(10, i, cb=0.12, cs=0.08, K_frac=0.9)
    assert abs(I["K"] - pg[pg.inst == i].K.iloc[0]) < 1e-6
for exp in ("tech_budget", "capacity"):
    assert sets[exp].groupby("inst").K.nunique().eq(1).all(), exp + ": allowance must not move with the lever"
# ---- checks against the manuscript's numbers (rounding of the printed values)
def row(exp, v): return S[(S.exp == exp) & np.isclose(S.value, v)].iloc[0]
def near(x, y, tol): assert abs(x - y) <= tol, (x, y)
r = row("allowance_unequal", 0.6); r7 = row("allowance_unequal", 0.7); r10 = row("allowance_unequal", 1.0); r11 = row("allowance_unequal", 1.1)
g1, g2 = r7.profit_rel/r.profit_rel - 1, r11.profit_rel/r10.profit_rel - 1
near(100*g1, 1.7, 0.05); near(100*g2, 1.1, 0.05); near(g1/g2, 1.6, 0.05)
expect = {("price_gap", 0.0): (0.2, 83.7, 40.8), ("price_gap", 0.04): (0.0, 85.0, 40.8), ("price_gap", 0.08): (-0.2, 87.1, 40.8),
          ("tech_budget", 0.0): (-0.3, 89.0, 49.6), ("tech_budget", 0.6): (0.0, 82.5, 40.8), ("tech_budget", 1.0): (0.0, 82.1, 39.1),
          ("capacity", 0.5): (-6.0, 73.1, 40.8), ("capacity", 0.7): (0.0, 82.5, 40.8), ("capacity", 1.0): (8.8, 96.6, 40.8)}
for (exp, v), (dp, e, me) in expect.items():
    x = row(exp, v); near(100*(x.profit_rel - 1), dp, 0.05); near(x.E_pct, e, 0.05); near(x.minE_pct, me, 0.05)
near(row("price_gap", 0.0).tech, 757, 0.5); near(row("price_gap", 0.08).tech, 140, 0.5)
near(100*(1 - row("capacity", 0.5).profit_rel/row("capacity", 1.0).profit_rel), 13.6, 0.05)
gi = lambda exp, v: sets[exp][np.isclose(sets[exp].value, v)].groupby("inst").mean(numeric_only=True)
a, b = gi("price_gap", 0.0), gi("price_gap", 0.08)
assert int((b.profit < a.profit).sum()) == 5 and int((b.E > a.E).sum()) == 3
a, b = gi("capacity", 0.5), gi("capacity", 1.0); assert int((b.E > a.E).sum()) == 5
sel = S[S.exp == "price_gap"].seller; assert sel.min() >= 0.6 - 1e-9 and sel.max() <= 0.7334
print("ALL SECTION 7 CHECKS PASSED")
