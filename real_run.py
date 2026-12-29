"""Realistic 100-item case (M5 California FOODS, DESNZ factors, realistic carbon prices), tight capacity (cap_frac 0.5),
budget 6,000 charged decoder calls as in the hard set; 3 runs each of the final hybrid and seeded NSGA-II."""
import os, sys, numpy as np, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import real_case as RC
from multiprocessing import Pool
def _load(n):
    sp = importlib.util.spec_from_file_location(n, os.path.join(HERE, n + ".py")); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
def one(job):
    meth, r = job[:2]; hi = len(job) > 2
    fn = os.path.join(HERE, "runs", f"real100{'_hiprice' if hi else ''}_{meth}_r{r}.npz")
    if os.path.exists(fn): return fn
    RF, R4 = _load("run_final"), _load("run_v4")
    # At cap_frac 0.5 none of the 60 random policies used only to sample a normalisation box is feasible here; the box
    # is not used by either solver (both discard initial_box's return value), so skip the sample when it is empty.
    orig = RF.S.initial_box
    def safe_box(P, seed=0, n=60):
        try: return orig(P, seed, n)
        except ValueError: return None, None
    RF.S.initial_box = safe_box; R4.initial_box = safe_box
    inst = RC.real_instance(obs=RC.OBS100, cap_frac=0.5)
    if hi: inst["cb"], inst["cs"] = 0.12, 0.08   # price change only: K, W, technology costs and budget stay at base
    if meth == "memetic":
        import memetic as MM; res = MM.memetic_nsga2(inst, 6000, seed=r)
    elif meth == "hybridG":
        import llh_gap as G; res = RF.final_hybrid(inst, 6000, seed=r, llhs=list(RF.LLHS) + [G.G1_slope_price, G.G2_emission_target])
    else:
        res = RF.final_hybrid(inst, 6000, seed=r) if meth == "hybrid" else R4.nsga2_seeded(inst, 6000, seed=r)
    np.savez(fn, F=res["F"], time=res["time"], evals=res["evals"]); return fn
if __name__ == "__main__":
    hi = len(sys.argv) > 1 and sys.argv[1] == "hiprice"   # argv[1]: base|hiprice
    meths = sys.argv[2].split(",") if len(sys.argv) > 2 else ["hybrid", "seeded"]
    jobs = [(m, r, 1) if hi else (m, r) for r in range(3) for m in meths]
    with Pool(3) as p:
        for f in p.imap_unordered(one, jobs): print(f, flush=True)
