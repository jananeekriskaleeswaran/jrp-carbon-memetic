"""Monotonicity of the item best response in the capacity penalty (Section 5.3, penalty bisection).
For 15 random (technology, weight) settings on each of four instances (main N=10 seed 111, main N=50 seed 131,
hard N=100 seed 301, hard N=200 seed 401), both prices, and 401 penalties on [0, 50], checks that the capacity use of
the best response at every T0 grid row never rises with the penalty, and that bisection feasibility (any row) is never
lost as the penalty rises. Expected output: 2,880,000 steps, 0 increases, 0 flips. Usage: python3 check_bisection_monotone.py"""
import os, sys, importlib.util, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S, mi_solvers2 as S2
sp = importlib.util.spec_from_file_location("R5", os.path.join(HERE, "run_v5.py")); R5 = importlib.util.module_from_spec(sp); sp.loader.exec_module(R5)
rng = np.random.default_rng(0); nus = np.linspace(0, 50, 401); viol = checks = flips = 0
for kind, N, seed in [("main", 10, 111), ("main", 50, 131), ("hard", 100, 301), ("hard", 200, 401)]:
    inst = R5.hard_instance(N, seed) if kind == "hard" else M.make_instance(N, seed)
    tab = S2.item_tables(inst); levels = S2.budget_levels(inst)
    for _ in range(15):
        lvl = levels[rng.integers(len(levels))]; mu = S.MUS[rng.integers(len(S.MUS))]
        for q in (inst["cs"], inst["cb"]):
            caps = np.array([S2.lagrangian_choice(inst, tab, lvl, mu, q, nu)[2] for nu in nus])
            d = np.diff(caps, axis=0); checks += d.size; viol += int((d > 1e-9*np.abs(caps[:-1]).max()).sum())
            f = (caps <= inst["W"]*(1 + 1e-9)).any(1); flips += int(np.any(f[:-1] & ~f[1:]))
print("steps", checks, "increases", viol, "feasibility flips", flips)
assert viol == 0 and flips == 0
