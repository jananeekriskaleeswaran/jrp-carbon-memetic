
"""Gate B: reference Pareto fronts for the five N=5 instances by enumerating every discrete choice
(k in {1,2,4,8}^5, budget-feasible technology levels, weight grid) with the decoder."""
import sys, os, itertools, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S
from multiprocessing import Pool
def task(args):
    seed, kk = args
    I = M.make_instance(5, seed); k = S.KSET[list(kk)]; out = []
    L = [l for l in itertools.product(range(5), repeat=3) if M.budget_ok(I, np.array(l))]
    for l in L:
        for m, mu in enumerate(S.MUS):
            r = M.decode(I, k, np.array(l), mu)
            if r["feasible"]: out.append((*k, *l, mu, r["profit"], r["E"], r["T0"]))
    # keep only this block's non-dominated points to save memory
    A = np.array(out); o = np.lexsort((-A[:,9], A[:,10])); best = -np.inf; keep = []
    for i in o:
        if A[i,9] > best + 1e-9: keep.append(i); best = A[i,9]
    return seed, A[keep]
if __name__ == "__main__":
    seeds = [101,102,103,104,105]; t = time.time()
    jobs = [(s, kk) for s in seeds for kk in itertools.product(range(4), repeat=5)]
    res = {s: [] for s in seeds}
    with Pool(4) as p:
        for i, (s, A) in enumerate(p.imap_unordered(task, jobs, chunksize=8)):
            res[s].append(A)
            if (i+1) % 512 == 0: print(f"gateB {i+1}/{len(jobs)} {time.time()-t:.0f}s", flush=True)
    hdr = "k0,k1,k2,k3,k4,l_order,l_storage,l_purchase,mu,profit,E,T0"
    for s in seeds:
        A = np.vstack(res[s]); o = np.lexsort((-A[:,9], A[:,10])); best = -np.inf; keep = []
        for i in o:
            if A[i,9] > best + 1e-9: keep.append(i); best = A[i,9]
        np.savetxt(os.path.join(HERE, f"exact_front_N5_s{s}.csv"), A[keep], delimiter=",", header=hdr, comments="", fmt="%.6g")
        print("gateB seed", s, "front points", len(keep), flush=True)
    print(f"gateB finished in {time.time()-t:.0f}s", flush=True)
