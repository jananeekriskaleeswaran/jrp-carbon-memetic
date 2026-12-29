"""Tables of the final paper: main study, enumerated benchmark, hard instances, ablation and managerial sweeps.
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
         "nsga2": lambda N, i, r: f"runs/main_N{N}_i{i}_nsga2_r{r}.npz", "mopso": lambda N, i, r: f"runs/main_N{N}_i{i}_mopso_r{r}.npz"}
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
np.savez("reference_fronts_final.npz", **refs)
m = pd.DataFrame(rows); m.to_csv("final_main_metrics.csv", index=False)
m.groupby(["N", "solver"]).agg(hv_mean=("hv_rel", "mean"), hv_sd=("hv_rel", "std"), igd_mean=("igd_ref", "mean"), time_median=("time", "median"), evals_max=("evals", "max")).reset_index().to_csv("final_main_summary.csv", index=False)
T = []
for b in ["decomposition", "hybrid-without-new-moves", "nsga2-seeded", "moead", "nsga2", "mopso"]: T += paired(m, "hybrid", b, list(SEEDS0))
T = pd.DataFrame(T); T["p_holm"] = holm(T.p); T.to_csv("final_main_tests.csv", index=False)
# ---- hard instances
HARD = {20: 221, 50: 251, 100: 301, 200: 401}; HF = {"hybrid": "hyb2-random", "hybrid-without-new-moves": "hyb-random", "nsga2-seeded": "nsga2-seeded"}
rows, hrefs = [], {}
for N, s0 in HARD.items():
    for i in range(s0, s0 + 5):
        runs = {(s, r): np.load(f"runs/v5_N{N}_i{i}_{f}_r{r}.npz") for s, f in HF.items() for r in range(5)}; runs[("decomposition", 0)] = np.load(f"runs/v5_N{N}_i{i}_decomposition_r0.npz")
        R = nd(np.vstack([z["F"] for z in runs.values()])); hrefs[f"N{N}_i{i}"] = R; RZ = scale(R, R); hvR = hv2(RZ)
        for (s, r), z in runs.items():
            Z = scale(nd(z["F"]), R); rows.append(dict(N=N, inst=i, solver=s, seed=r, hv_rel=hv2(Z)/hvR, igd_ref=igd(Z, RZ), time=float(z["time"]), evals=int(z["evals"])))
h = pd.DataFrame(rows); h.to_csv("final_hard_metrics.csv", index=False)
h.groupby(["N", "solver"]).agg(hv_mean=("hv_rel", "mean"), hv_sd=("hv_rel", "std"), igd_mean=("igd_ref", "mean"), time_median=("time", "median"), evals_max=("evals", "max")).reset_index().to_csv("final_hard_summary.csv", index=False)
TH = []
for b in ["nsga2-seeded", "hybrid-without-new-moves", "decomposition"]: TH += paired(h, "hybrid", b, list(HARD))
TH = pd.DataFrame(TH); TH["p_holm"] = holm(TH.p); TH.to_csv("final_hard_tests.csv", index=False)
# ---- ablation of the final hybrid
A = []
for tag, N, s0, nr, hard in [("noprice", 50, 131, 10, False), ("noseed", 50, 131, 10, False), ("noprice-hard", 100, 301, 3, True), ("noseed-hard", 100, 301, 3, True)]:
    for i in range(s0, s0 + 5):
        R = (hrefs if hard else refs)[f"N{N}_i{i}"]; hvR = hv2(scale(R, R))
        for r in range(nr):
            z = np.load(f"runs/fin_{tag}_N{N}_i{i}_r{r}.npz")
            full = (h if hard else m); full = full[(full.N == N) & (full.inst == i) & (full.solver == "hybrid") & (full.seed == r)].hv_rel.item()
            A.append(dict(variant=tag.replace("-hard", ""), set="hard" if hard else "main", N=N, inst=i, seed=r, hv_variant=hv2(scale(nd(z["F"]), R))/hvR, hv_full=full, time=float(z["time"])))
A = pd.DataFrame(A); A.to_csv("final_ablation_metrics.csv", index=False); AT = []
for (v, st, N), d in A.groupby(["variant", "set", "N"], sort=False):
    z, p = wilcoxon(d.hv_variant - d.hv_full); AT.append(dict(variant=v, set=st, N=N, hv_full=d.hv_full.mean(), hv_variant=d.hv_variant.mean(), mean_diff=(d.hv_variant - d.hv_full).mean(), worse=int((d.hv_variant < d.hv_full).sum()), n=len(d), z=z, p=p))
AT = pd.DataFrame(AT); AT["p_holm"] = holm(AT.p); AT.to_csv("final_ablation_tests.csv", index=False)
# ---- managerial sweeps (Section 7): computed by analyse_managerial_corrected.py, which uses the Section 6.1 baseline at
# every level of a lever and the one-at-a-time price-gap rerun (audit_pricegap_fixed.py). The earlier block here divided by a
# baseline recomputed at each level and used the fin_man_price_gap_* runs, whose allowance, capacity and costs moved with the gap.
import runpy; runpy.run_path(os.path.join(HERE, "analyse_managerial_corrected.py"), run_name="__main__")
print("final analysis written")
