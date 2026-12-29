"""Memetic NSGA-II added to the main and hard comparisons (writes mem_* files; the paper files are untouched): main study, enumerated benchmark, hard instances, ablation and managerial sweeps.
Usage: python3 analyse_final.py (after run_experiments.py, gate_b_exact.py, run_v2.py, run_v3.py, run_v4.py, run_v5.py, run_final.py)."""
import os, sys, glob, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
exec(open("analyse.py").read().split('if __name__')[0].replace("HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)", ""))
rng = np.random.default_rng(20261221)
def boot_ci(D):
    ni, ns = D.shape; b = np.empty(10000)
    for k in range(10000): ii = rng.integers(0, ni, ni); jj = rng.integers(0, ns, (ni, ns)); b[k] = D[ii[:, None], jj].mean()
    return np.quantile(b, .025), np.quantile(b, .975)
def paired(m, a, b, groups):
    T = []
    for g in groups:
        sub = m[m.N == g]; pa = sub[sub.solver == a].set_index(["inst", "seed"]).hv_rel
        if b == "decomposition":
            dec = sub[sub.solver == b].set_index("inst").hv_rel; pb = pd.Series(dec.reindex(pa.index.get_level_values(0)).values, index=pa.index)
        else: pb = sub[sub.solver == b].set_index(["inst", "seed"]).hv_rel.reindex(pa.index)
        d = (pa - pb).values; z, p = wilcoxon(d); lo, hi = boot_ci((pa - pb).unstack("seed").values)
        T.append(dict(N=g, a=a, b=b, mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, wins_a=int((d > 0).sum()), wins_b=int((d < 0).sum()), z=z, p=p))
    return T
# ---- main study
FILES = {"hybrid": lambda N, i, r: f"runs/fin_hybrid_N{N}_i{i}_r{r}.npz", "hybrid-without-new-moves": lambda N, i, r: f"runs/v3_N{N}_i{i}_hyb-random_r{r}.npz",
         "nsga2-seeded": lambda N, i, r: f"runs/v4_N{N}_i{i}_nsga2-seeded_r{r}.npz", "moead": lambda N, i, r: f"runs/v4_N{N}_i{i}_moead_r{r}.npz",
         "nsga2": lambda N, i, r: f"runs/main_N{N}_i{i}_nsga2_r{r}.npz", "mopso": lambda N, i, r: f"runs/main_N{N}_i{i}_mopso_r{r}.npz",
         "memetic": lambda N, i, r: f"runs/mem_main_N{N}_i{i}_r{r}.npz"}
rows, refs = [], {}
for N, s0 in SEEDS0.items():
    for i in range(s0, s0 + 5):
        runs = {(s, r): np.load(f(N, i, r)) for s, f in FILES.items() for r in range(10)}; runs[("decomposition", 0)] = np.load(f"runs/v2_N{N}_i{i}_lagdec_r0.npz")
        P = [z["F"] for z in runs.values()]
        if N == 5:
            E = pd.read_csv(f"exact_front_N5_s{i}.csv"); ex = nd(np.column_stack((-E.profit.values, E.E.values))); P.append(ex)
        R = nd(np.vstack(P)); refs[f"N{N}_i{i}"] = R; RZ = scale(R, R); hvR = hv2(RZ)
        for (s, r), z in runs.items():
            Z = scale(nd(z["F"]), R); rows.append(dict(N=N, inst=i, solver=s, seed=r, hv_rel=hv2(Z)/hvR, igd_ref=igd(Z, RZ), time=float(z["time"]), evals=int(z["evals"])))
        if N == 5: rows.append(dict(N=N, inst=i, solver="enumerated", seed=0, hv_rel=hv2(scale(ex, R))/hvR, igd_ref=igd(scale(ex, R), RZ), time=np.nan, evals=1167360))
np.savez("mem_reference_fronts_final.npz", **refs)
m = pd.DataFrame(rows); m.to_csv("mem_final_main_metrics.csv", index=False)
m.groupby(["N", "solver"]).agg(hv_mean=("hv_rel", "mean"), hv_sd=("hv_rel", "std"), igd_mean=("igd_ref", "mean"), time_median=("time", "median"), evals_max=("evals", "max")).reset_index().to_csv("mem_final_main_summary.csv", index=False)
T = []
for b in ["hybrid", "nsga2-seeded", "decomposition", "moead", "nsga2", "mopso"]: T += paired(m, "memetic", b, list(SEEDS0))
T = pd.DataFrame(T); T["p_holm"] = holm(T.p); T.to_csv("mem_final_main_tests.csv", index=False)
# ---- hard instances
HARD = {20: 221, 50: 251, 100: 301, 200: 401}; HF = {"hybrid": "hyb2-random", "hybrid-without-new-moves": "hyb-random", "nsga2-seeded": "nsga2-seeded"}
rows, hrefs = [], {}
for N, s0 in HARD.items():
    for i in range(s0, s0 + 5):
        runs = {(s, r): np.load(f"runs/v5_N{N}_i{i}_{f}_r{r}.npz") for s, f in HF.items() for r in range(5)}; runs.update({("memetic", r): np.load(f"runs/mem_hard_N{N}_i{i}_r{r}.npz") for r in range(5)}); runs[("decomposition", 0)] = np.load(f"runs/v5_N{N}_i{i}_decomposition_r0.npz")
        R = nd(np.vstack([z["F"] for z in runs.values()])); hrefs[f"N{N}_i{i}"] = R; RZ = scale(R, R); hvR = hv2(RZ)
        for (s, r), z in runs.items():
            Z = scale(nd(z["F"]), R); rows.append(dict(N=N, inst=i, solver=s, seed=r, hv_rel=hv2(Z)/hvR, igd_ref=igd(Z, RZ), time=float(z["time"]), evals=int(z["evals"])))
h = pd.DataFrame(rows); h.to_csv("mem_final_hard_metrics.csv", index=False)
h.groupby(["N", "solver"]).agg(hv_mean=("hv_rel", "mean"), hv_sd=("hv_rel", "std"), igd_mean=("igd_ref", "mean"), time_median=("time", "median"), evals_max=("evals", "max")).reset_index().to_csv("mem_final_hard_summary.csv", index=False)
TH = []
for b in ["hybrid", "nsga2-seeded", "decomposition"]: TH += paired(h, "memetic", b, list(HARD))
TH = pd.DataFrame(TH); TH["p_holm"] = holm(TH.p); TH.to_csv("mem_final_hard_tests.csv", index=False)
