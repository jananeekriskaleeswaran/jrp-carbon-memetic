
"""Main study and LLH-group ablation. Every run saved to runs/*.npz; existing files are skipped (resumable).
Usage: python3 run_experiments.py main|ablation"""
import sys, os, pickle, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S
from multiprocessing import Pool
OUT = os.path.join(HERE, "runs"); os.makedirs(OUT, exist_ok=True)
BUDGET = {5: 2000, 10: 3000, 20: 4000, 50: 5000}
SEEDS0 = {5: 101, 10: 111, 20: 121, 50: 131}          # instance seeds: SEEDS0[N] + 0..4
SOLVERS = ["nsga2", "mopso", "hh-random", "hh-swucb", "hh-tabq", "hh-dqn"]
NET = pickle.load(open(os.path.join(HERE, "dqn_selector.pkl"), "rb"))
def one(job):
    N, iseed, solver, rseed, mask, tag = job
    fn = os.path.join(OUT, f"{tag}_N{N}_i{iseed}_{solver}_r{rseed}.npz")
    if os.path.exists(fn): return fn, 0.0
    inst = M.make_instance(N, iseed); B = BUDGET[N]
    if solver == "nsga2":   r = S.nsga2(inst, B, seed=rseed)
    elif solver == "mopso": r = S.mopso(inst, B, seed=rseed)
    else:
        sel = solver.split("-")[1]
        r = S.hyper_heuristic(inst, B, sel, seed=rseed, net=NET if sel == "dqn" else None, llh_mask=mask, max_iter=None if mask is None else 5*B)
    np.savez(fn, F=r["F"], trace=np.array(r["trace"]), time=r["time"], evals=r["evals"],
             usage=r.get("usage", np.zeros(0)), ideal=r["box"][0], nadir=r["box"][1],
             S_k=np.array([s[0] for s in r["S"]]), S_l=np.array([s[1] for s in r["S"]]), S_m=np.array([s[2] for s in r["S"]]))
    return fn, r["time"]
def jobs_main(sizes=(5,10,20,50), seeds=range(10)):
    return [(N, SEEDS0[N]+i, s, rs, None, "main") for N in sizes for i in range(5) for s in SOLVERS for rs in seeds]
def jobs_ablation(sizes=(10,20), seeds=range(10)):
    J = []
    for g, idx in S.GROUPS.items():
        mask = [j for j in range(12) if j not in idx]
        J += [(N, SEEDS0[N]+i, "hh-swucb", rs, mask, f"abl-no{g}") for N in sizes for i in range(5) for rs in seeds]
    return J
if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "main"
    J = jobs_main() if what == "main" else jobs_ablation()
    t = time.time(); done = 0
    with Pool(4) as p:
        for fn, dt in p.imap_unordered(one, J, chunksize=1):
            done += 1
            if done % 25 == 0: print(f"{what} {done}/{len(J)} {time.time()-t:.0f}s", flush=True)
    print(f"{what} finished {len(J)} runs in {time.time()-t:.0f}s", flush=True)
