"""Problem-specific LLH study. Usage: python3 run_v2.py
New hyper-heuristic (random and SW-UCB selection) on all 20 instances x 10 seeds, the standalone decomposition,
dual bounds, and an ablation (each LLH group off, random selection, N = 20). Resumable: existing files are skipped."""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S, mi_solvers2 as S2
from multiprocessing import Pool
OUT = os.path.join(HERE, "runs"); os.makedirs(OUT, exist_ok=True)
BUDGET = {5: 2000, 10: 3000, 20: 4000, 50: 5000}; SEEDS0 = {5: 101, 10: 111, 20: 121, 50: 131}
def one(job):
    kind, N, i, solver, r, mask = job
    fn = os.path.join(OUT, f"{kind}_N{N}_i{i}_{solver}_r{r}.npz")
    if os.path.exists(fn): return fn
    inst = M.make_instance(N, i)
    if solver == "lagdec":
        import time; t = time.time(); F = S2.lagdec(inst); np.savez(fn, F=F[np.lexsort((F[:, 1], F[:, 0]))][np.r_[True, np.diff(np.minimum.accumulate(F[np.lexsort((F[:, 1], F[:, 0]))][:, 1])) < -1e-9]], time=time.time() - t, evals=0)
    elif solver == "bounds":
        import time; t = time.time()
        UB = S2.dual_bounds(inst, qs=np.linspace(inst["cs"], inst["cb"], 3), nus=np.concatenate(([0.0], np.geomspace(0.01, 20, 20))))
        np.savez(fn, UB=UB, mus=S.MUS, time=time.time() - t)
    else:
        sel = solver.split("-")[1]
        res = S2.hyper_heuristic2(inst, BUDGET[N], sel, seed=r, llh_mask=mask, max_iter=None if mask is None else 5 * BUDGET[N])
        np.savez(fn, F=res["F"], time=res["time"], evals=res["evals"], usage=res["usage"], trace=np.array(res["trace"]))
    return fn
if __name__ == "__main__":
    J = []
    for N, s0 in SEEDS0.items():
        for i in range(s0, s0 + 5):
            J += [("v2", N, i, "lagdec", 0, None), ("v2", N, i, "bounds", 0, None)]
            J += [("v2", N, i, s, r, None) for s in ("hh2-random", "hh2-swucb") for r in range(10)]
    allidx = list(range(len(S2.LLHS2)))
    for g, idx in S2.GROUPS2.items():
        mask = [a for a in allidx if a not in idx]
        J += [(f"abl2-no{g}", 20, i, "hh2-random", r, mask) for i in range(121, 126) for r in range(10)]
    J.sort(key=lambda j: -j[1])                       # large instances first
    with Pool(3) as p:
        for k, fn in enumerate(p.imap_unordered(one, J), 1):
            if k % 25 == 0: print(f"v2 {k}/{len(J)}", flush=True)
    print("V2 DONE", flush=True)
