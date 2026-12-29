"""Section 6.8, Table 9: relative hypervolume of each run of the calibrated 100-item case against the combined
front of all runs of the three reported methods at each price level. Writes real_case_results.csv.
Usage: python3 analyse_real_case.py"""
import os, sys, numpy as np, pandas as pd, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_solvers as S
sp = importlib.util.spec_from_file_location("rv3", os.path.join(HERE, "run_v3.py")); R3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(R3)
rows = []
for tag, prices in (("", "buy 0.045, sell 0.012"), ("_hiprice", "buy 0.12, sell 0.08")):
    L = {m: [np.load(os.path.join(HERE, "runs", f"real100{tag}_{m}_r{r}.npz")) for r in range(3)] for m in ("memetic", "seeded", "hybrid")}
    allF = np.vstack([z["F"] for m in L for z in L[m]]); ref = allF[R3.nd_idx(allF)]
    ideal, nadir = ref.min(0), ref.max(0); H = S.hv2d(ref, ideal, nadir)
    for m in L:
        for r, z in enumerate(L[m]):
            rows.append(dict(prices=prices, method=m, run=r, hv_rel=S.hv2d(z["F"], ideal, nadir) / H, evals=int(z["evals"]), time=float(z["time"])))
    print(prices, "front emissions (t):", round(ref[:, 1].min() / 1000, 1), "to", round(ref[:, 1].max() / 1000, 1),
          "| profit span ($):", round(ref[:, 0].max() - ref[:, 0].min()))
d = pd.DataFrame(rows); d.to_csv(os.path.join(HERE, "real_case_results.csv"), index=False)
print(d.pivot_table(index="method", columns=["prices", "run"], values="hv_rel").round(4).to_string())
