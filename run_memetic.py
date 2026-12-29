"""Memetic NSGA-II (memetic.py, design fixed 25 Dec 2026) on the main set (N = 5, 10, 20, 50; 5 instances; 10 runs)
and the hard set (N = 20, 50, 100, 200; 5 instances; 5 runs; capacity 50%), same instances, seeds and budgets as
every other method. Resumable: existing run files are skipped. Usage: nohup python3 run_memetic.py &"""
import os, sys, numpy as np, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M
from multiprocessing import Pool
def _load(n):
    sp = importlib.util.spec_from_file_location(n, os.path.join(HERE, n + ".py")); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
BUDGET = {5: 2000, 10: 3000, 20: 4000, 50: 5000}; SEEDS0 = {5: 101, 10: 111, 20: 121, 50: 131}
HARD = {20: (221, 4000), 50: (251, 5000), 100: (301, 6000), 200: (401, 8000)}
def one(job):
    kind, N, i, r = job; fn = os.path.join(HERE, "runs", f"mem_{kind}_N{N}_i{i}_r{r}.npz")
    if os.path.exists(fn): return fn
    MM, R5 = _load("memetic"), _load("run_v5")
    inst = R5.hard_instance(N, i) if kind == "hard" else M.make_instance(N, i)
    B = HARD[N][1] if kind == "hard" else BUDGET[N]
    res = MM.memetic_nsga2(inst, B, seed=r); np.savez(fn, **res); return fn
if __name__ == "__main__":
    J = [("main", N, i, r) for N, s0 in SEEDS0.items() for i in range(s0, s0 + 5) for r in range(10)]
    J += [("hard", N, i, r) for N, (s0, B) in HARD.items() for i in range(s0, s0 + 5) for r in range(5)]
    J.sort(key=lambda j: -j[1])
    with Pool(3) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 25 == 0: print(f"mem {k}/{len(J)}", flush=True)
    print("MEM DONE", flush=True)
