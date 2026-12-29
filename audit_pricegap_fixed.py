"""Audit rerun of the price-gap sweep (Section 7.2) as a one-at-a-time experiment: each instance is built once at the
base prices (buy 0.12, sell 0.08, allowance 90% of baseline), and only the two permit prices are then changed, so the
allowance K, warehouse capacity W, technology costs and budget stay at their base values. Same hybrid, instances, seeds and
budget (2,000 calls) as run_final.py. Usage: python3 audit_pricegap_fixed.py"""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M
import importlib.util
from multiprocessing import Pool
spec = importlib.util.spec_from_file_location("rf", os.path.join(HERE, "run_final.py")); rf = importlib.util.module_from_spec(spec); spec.loader.exec_module(rf)
OUT = os.path.join(HERE, "runs")
def one(job):
    gap, i, r = job; fn = os.path.join(OUT, f"audit_pricegap_{gap}_i{i}_r{r}.npz")
    if os.path.exists(fn): return fn
    inst = M.make_instance(10, i, cb=0.12, cs=0.08, K_frac=0.9); E0 = inst["K"]/0.9
    inst = dict(inst); inst["cb"], inst["cs"] = 0.10 + gap/2, 0.10 - gap/2
    res = rf.final_hybrid(inst, rf.MAN_B, seed=r)
    np.savez(fn, **res, K=inst["K"], E0=E0, G=inst["cost"][np.arange(3), res["best_l"]].sum()); return fn
if __name__ == "__main__":
    J = [(g, i, r) for g in [0.0, 0.02, 0.04, 0.06, 0.08] for i in rf.MAN_INSTS for r in rf.MAN_SEEDS]
    with Pool(3) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 15 == 0: print(f"pricegap {k}/{len(J)}", flush=True)
    print("PRICEGAP DONE", flush=True)
