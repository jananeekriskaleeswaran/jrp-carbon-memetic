"""Recompute metrics, tests and paired effects from runs/*.npz and the exact fronts.
Usage: python3 analyse.py   (numpy and pandas only)
Writes metrics_main.csv, summary_main.csv, wilcoxon_hv.csv, ablation_metrics.csv, ablation_tests.csv,
paired_effects.csv, reference_fronts.npz."""
import os, glob, math, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
SOLVERS = ["nsga2", "mopso", "hh-random", "hh-swucb", "hh-tabq", "hh-dqn"]
SEEDS0 = {5: 101, 10: 111, 20: 121, 50: 131}

def nd(F):                                   # F: (-profit, E), both minimised; keep non-dominated points
    F = F[np.lexsort((F[:, 1], F[:, 0]))]; keep = []; best = np.inf
    for i, (f0, f1) in enumerate(F):
        if f1 < best - 1e-9: keep.append(i); best = f1
    return F[keep]

def scale(F, R):                             # objectives scaled to [0,1] on the reference front's range
    lo, hi = R.min(0), R.max(0); return (F - lo) / (hi - lo)

def hv2(Z, ref=(1.1, 1.1)):
    Z = Z[(Z[:, 0] < ref[0]) & (Z[:, 1] < ref[1])]
    if len(Z) == 0: return 0.0
    Z = Z[np.argsort(Z[:, 0])]; h = 0.0; y = ref[1]
    for x, z in Z:
        if z < y: h += (ref[0] - x) * (y - z); y = z
    return h

def igd(Z, RZ): return np.mean(np.min(np.linalg.norm(RZ[:, None, :] - Z[None, :, :], axis=2), axis=1))

def run_file(tag, N, i, s, r): return f"runs/{tag}_N{N}_i{i}_{s}_r{r}.npz"

def wilcoxon(d):                             # two-sided signed-rank test, normal approximation, zeros dropped
    d = np.asarray(d); d = d[d != 0]; n = len(d)
    a = np.abs(d); o = np.argsort(a); ranks = np.empty(n); i = 0; tie = 0.0
    while i < n:
        j = i
        while j + 1 < n and a[o[j + 1]] == a[o[i]]: j += 1
        ranks[o[i:j + 1]] = (i + j) / 2 + 1; t = j - i + 1; tie += t ** 3 - t; i = j + 1
    W = ranks[d > 0].sum(); mu = n * (n + 1) / 4; sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie / 48)
    z = (W - mu) / sd; return z, math.erfc(abs(z) / math.sqrt(2))

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj

if __name__ == "__main__":
    refs, rows = {}, []
    for N, s0 in SEEDS0.items():
        for i in range(s0, s0 + 5):
            P = [np.load(run_file("main", N, i, s, r))["F"] for s in SOLVERS for r in range(10)]
            ex = None
            if N == 5:
                E = pd.read_csv(f"exact_front_N5_s{i}.csv"); ex = nd(np.column_stack((-E.profit.values, E.E.values))); P.append(ex)
            R = nd(np.vstack(P)); refs[f"N{N}_i{i}"] = R; RZ = scale(R, R); hvR = hv2(RZ)
            for s in SOLVERS:
                for r in range(10):
                    z = np.load(run_file("main", N, i, s, r)); F = nd(z["F"]); Z = scale(F, R)
                    row = dict(N=N, inst=i, solver=s, seed=r, hv_rel=hv2(Z) / hvR, igd_ref=igd(Z, RZ),
                               front=len(z["F"]), time=float(z["time"]), evals=int(z["evals"]))
                    if ex is not None:
                        EZ = scale(ex, R); row["hv_vs_exact"] = hv2(Z) / hv2(EZ); row["igd_exact"] = igd(Z, EZ)
                    rows.append(row)
    np.savez("reference_fronts.npz", **refs)
    m = pd.DataFrame(rows); m.to_csv("metrics_main.csv", index=False)
    m.groupby(["N", "solver"]).agg(hv_mean=("hv_rel", "mean"), hv_sd=("hv_rel", "std"), igd_mean=("igd_ref", "mean"),
        igd_sd=("igd_ref", "std"), time_median=("time", "median")).reset_index().to_csv("summary_main.csv", index=False)
    comps = [("hh-random", "nsga2"), ("hh-swucb", "nsga2"), ("hh-random", "mopso"), ("hh-random", "hh-dqn"),
             ("hh-swucb", "hh-dqn"), ("hh-random", "hh-swucb"), ("hh-tabq", "hh-random")]
    T, PE = [], []; rng = np.random.default_rng(20261220)
    for N in SEEDS0:
        sub = m[m.N == N]
        for a, b in comps:
            pa = sub[sub.solver == a].set_index(["inst", "seed"]).hv_rel; pb = sub[sub.solver == b].set_index(["inst", "seed"]).hv_rel.reindex(pa.index)
            d = (pa - pb).values; z, p = wilcoxon(d)
            T.append(dict(N=N, a=a, b=b, mean_diff=d.mean(), median_diff=np.median(d), wins_a=(d > 0).sum(), wins_b=(d < 0).sum(), ties=(d == 0).sum(), z=z, p=p))
            D = (pa - pb).unstack("seed").values; ni, ns = D.shape; boot = np.empty(10000)
            for k in range(10000):                # two-stage bootstrap: instances, then seeds within instance
                ii = rng.integers(0, ni, ni); jj = rng.integers(0, ns, (ni, ns)); boot[k] = D[ii[:, None], jj].mean()
            PE.append(dict(N=N, A=a, B=b, pairs=d.size, mean_diff=d.mean(), ci_lo=np.quantile(boot, .025), ci_hi=np.quantile(boot, .975),
                           median_diff=np.median(d), prob_A_better=(d > 0).mean() + 0.5 * (d == 0).mean(), dz=d.mean() / d.std(ddof=1)))
    T = pd.DataFrame(T); T["p_holm"] = holm(T.p); T.to_csv("wilcoxon_hv.csv", index=False)
    pd.DataFrame(PE).to_csv("paired_effects.csv", index=False)
    # LLH-group ablation (SW-UCB with one group off), scored against the main study's reference fronts
    A = []
    for g in ["cycle", "tech", "weight", "sampling"]:
        for N in (10, 20):
            for i in range(SEEDS0[N], SEEDS0[N] + 5):
                R = refs[f"N{N}_i{i}"]; hvR = hv2(scale(R, R))
                for r in range(10):
                    z = np.load(run_file(f"abl-no{g}", N, i, "hh-swucb", r))
                    full = m[(m.N == N) & (m.inst == i) & (m.solver == "hh-swucb") & (m.seed == r)].hv_rel.item()
                    A.append(dict(group=g, N=N, inst=i, seed=r, hv_ablated=hv2(scale(nd(z["F"]), R)) / hvR, hv_full=full, evals=int(z["evals"])))
    A = pd.DataFrame(A); A.to_csv("ablation_metrics.csv", index=False); AT = []
    for (g, N), d in A.groupby(["group", "N"], sort=False):
        z, p = wilcoxon(d.hv_ablated - d.hv_full)
        AT.append(dict(group=g, N=N, hv_full=d.hv_full.mean(), hv_ablated=d.hv_ablated.mean(), mean_diff=(d.hv_ablated - d.hv_full).mean(),
                       worse=(d.hv_ablated < d.hv_full).sum(), z=z, p=p, evals_used=d.evals.mean()))
    AT = pd.DataFrame(AT); AT["p_holm"] = holm(AT.p); AT.to_csv("ablation_tests.csv", index=False)
    print("main metrics, tests and paired effects written")
