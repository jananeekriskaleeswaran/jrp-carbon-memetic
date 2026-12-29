"""Audit checks of the methodology (decoder resolution, Proposition 1 premises, decomposition agreement, reference-front
sensitivity, budget accounting). Regenerates the audit_*.csv files from the code and the saved run files.
Usage: python3 audit_checks.py            (about 2 minutes on four cores)"""
import os, sys, glob, inspect, numpy as np, pandas as pd, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S, mi_solvers2 as S2
spec = importlib.util.spec_from_file_location("rv5", os.path.join(HERE, "run_v5.py")); rv5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(rv5)
exec(open("analyse.py").read().split("if __name__")[0].replace("HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)", ""))

# 1. decoder grid resolution: default decoder vs 240 T0 x 51 f points with a 65-point refinement
TF, FF = np.geomspace(0.02, 8.0, 240), np.linspace(0.5, 1.0, 51)
def decode_fine(inst, k, l, mu):
    a = M.decode(inst, k, l, mu, T0_grid=TF, refine=False, F_grid=FF)
    if not a["feasible"]: return a
    i = int(np.argmin(np.abs(TF - a["T0"]))); b = M.decode(inst, k, l, mu, T0_grid=np.linspace(TF[max(i-1, 0)], TF[min(i+1, len(TF)-1)], 65), refine=False, F_grid=FF)
    return b if (b["feasible"] and b["obj"] >= a["obj"]) else a
rows = []; rng = np.random.default_rng(20261223)
for sname, N, insts, hard in [("main", 10, range(111, 116), False), ("main", 50, range(131, 136), False), ("hard", 100, range(301, 306), True)]:
    for i in insts:
        inst = rv5.hard_instance(N, i) if hard else M.make_instance(N, i); P = S.Problem(inst, 10**9)
        sols = [P.random_solution(rng) for _ in range(15)]
        for fn in sorted(glob.glob(f"runs/fin_noprice-hard_N{N}_i{i}_r*.npz" if hard else f"runs/fin_hybrid_N{N}_i{i}_r*.npz"))[:5]:
            z = np.load(fn); sols.append((np.searchsorted(S.KSET, z["best_k"]), z["best_l"], 0))
        for j, s in enumerate(sols):
            k, l, mu = S.KSET[s[0]], np.asarray(s[1]), S.MUS[s[2]]; a = M.decode(inst, k, l, mu); b = decode_fine(inst, k, l, mu)
            rows.append(dict(set=sname, N=N, inst=i, src="random" if j < 15 else "best-profit", feas_def=a["feasible"], feas_fine=b["feasible"],
                             obj_def=a["obj"], obj_fine=b["obj"], E_def=a["E"], E_fine=b["E"], p_def=a["profit"], p_fine=b["profit"]))
G = pd.DataFrame(rows); ok = G.feas_def & G.feas_fine
G["gain"] = np.where(ok, (G.obj_fine-G.obj_def)/G.obj_def.abs(), np.nan); G["dE"] = np.where(ok, (G.E_fine-G.E_def)/G.E_def, np.nan); G["dP"] = np.where(ok, (G.p_fine-G.p_def)/G.p_def.abs(), np.nan)
G.to_csv("audit_grid_resolution.csv", index=False)
print("1 grid: n=%d, feasibility disagreements=%d, gain mean %.4f%% (min %.4f%%, max %.4f%%), |dE| max %.3f%%" % (len(G), int((G.feas_def != G.feas_fine).sum()), 100*G.gain.mean(), 100*G.gain.min(), 100*G.gain.max(), 100*G.dE.abs().max()))
print(G.groupby(["set", "N"]).gain.agg(["count", "mean", "max"]).to_string())

# 2. Proposition 1 premises on the decoder (monotonicity of E(x(q)); interior prices), seed 7
src = inspect.getsource(M.decode).replace('for q in (inst["cs"], inst["cb"]):', 'for q in QS:').replace('def decode(inst, k, lvl, mu,', 'def decode_q(inst, k, lvl, mu, QS=None,').replace('sub = decode(inst', 'sub = decode_q(inst').replace('mu, T0_grid=np.linspace(lo, hi, 17)', 'mu, QS=QS, T0_grid=np.linspace(lo, hi, 17)')
ns = dict(M.__dict__); exec(src, ns); decode_q = ns["decode_q"]
qs = np.linspace(0.08, 0.12, 41); prop = []; rp = np.random.default_rng(7)
for i in range(111, 116):
    inst = M.make_instance(10, i); P = S.Problem(inst, 10**9)
    for t in range(20):
        s = P.random_solution(rp); k, l = S.KSET[s[0]], s[1]; Eq = []
        for q in qs:
            J = dict(inst); J["cb"] = J["cs"] = q; J["K"] = 0.0; Eq.append(M.decode(J, k, l, 0.0)["E"])
        Eq = np.array(Eq); dE = np.diff(Eq)/Eq[:-1]; a = M.decode(inst, k, l, 0.0); b = decode_q(inst, k, l, 0.0, QS=np.linspace(inst["cs"], inst["cb"], 21))
        prop.append(dict(inst=i, rep=t, max_rise=float(dE.max()), max_drop=float(-dE.min()), hold_possible=bool(Eq[-1] < inst["K"] < Eq[0]),
                         obj_gain_interior=(b["obj"]-a["obj"])/abs(a["obj"]) if a["feasible"] else np.nan))
Pq = pd.DataFrame(prop); Pq.to_csv("audit_prop1_premises.csv", index=False)
print("2 premises: max rise %.3g, max drop %.4f, hold possible %d of %d, max interior gain %.3g" % (Pq.max_rise.max(), Pq.max_drop.max(), Pq.hold_possible.sum(), len(Pq), Pq.obj_gain_interior.max()))

# 3. decomposition vs direct evaluation, 1,152 policies
rd = np.random.default_rng(11); worst = 0.0; n = 0
for i in [111, 131, 301]:
    inst = rv5.hard_instance(100, i) if i == 301 else M.make_instance(10 if i == 111 else 50, i); tab = S2.item_tables(inst); L = S2.budget_levels(inst)
    for t in range(384):
        lvl = L[rd.integers(len(L))]; mu = S.MUS[rd.integers(12)]; q = (inst["cs"], inst["cb"])[rd.integers(2)]; nu = S2.NUG[rd.integers(7)]
        prof, E, cap, j = S2.lagrangian_choice(inst, tab, lvl, mu, q, nu); r = rd.integers(len(S2.T0G))
        k = S.KSET[j[r] // S2.nF]; F = S2.FG[j[r] % S2.nF]; p2, E2, c2 = M._evaluate(inst, k, lvl, np.array([S2.T0G[r]]), F[None, :])
        worst = max(worst, abs(p2[0]-prof[r])/abs(prof[r]), abs(E2[0]-E[r])/E[r], abs(c2[0]-cap[r])/cap[r]); n += 1
print("3 decomposition agreement: %d policies, max relative difference %.2g" % (n, worst)); assert worst < 1e-12

# 4. reference-front sensitivity: each pair re-scored against a reference without both compared methods
FILES = {"hybrid": "runs/fin_hybrid_N{N}_i{i}_r{r}.npz", "hybrid-without-new-moves": "runs/v3_N{N}_i{i}_hyb-random_r{r}.npz", "nsga2-seeded": "runs/v4_N{N}_i{i}_nsga2-seeded_r{r}.npz",
         "moead": "runs/v4_N{N}_i{i}_moead_r{r}.npz", "nsga2": "runs/main_N{N}_i{i}_nsga2_r{r}.npz", "mopso": "runs/main_N{N}_i{i}_mopso_r{r}.npz"}
HF = {"hybrid": "hyb2-random", "hybrid-without-new-moves": "hyb-random", "nsga2-seeded": "nsga2-seeded"}
pairs = [("hybrid", "nsga2-seeded"), ("hybrid", "hybrid-without-new-moves")]; out = []
for setname, sizes, nr in [("main", {5: 101, 10: 111, 20: 121, 50: 131}, 10), ("hard", {20: 221, 50: 251, 100: 301, 200: 401}, 5)]:
    for N, s0 in sizes.items():
        for i in range(s0, s0+5):
            if setname == "main":
                runs = {(s, r): np.load(f.format(N=N, i=i, r=r))["F"] for s, f in FILES.items() for r in range(nr)}; dec = np.load(f"runs/v2_N{N}_i{i}_lagdec_r0.npz")["F"]
                ex = [nd(np.column_stack((-pd.read_csv(f"exact_front_N5_s{i}.csv").profit.values, pd.read_csv(f"exact_front_N5_s{i}.csv").E.values)))] if N == 5 else []
            else:
                runs = {(s, r): np.load(f"runs/v5_N{N}_i{i}_{f}_r{r}.npz")["F"] for s, f in HF.items() for r in range(nr)}; dec = np.load(f"runs/v5_N{N}_i{i}_decomposition_r0.npz")["F"]; ex = []
            for a, b in pairs:
                R = nd(np.vstack([F for (s, r), F in runs.items() if s not in (a, b)] + [dec] + ex)); hR = hv2(scale(R, R))
                for r in range(nr): out.append(dict(set=setname, N=N, inst=i, seed=r, a=a, b=b, d=hv2(scale(nd(runs[(a, r)]), R))/hR - hv2(scale(nd(runs[(b, r)]), R))/hR))
L = pd.DataFrame(out); L.to_csv("audit_reference_sensitivity.csv", index=False)
T = L.groupby(["set", "N", "a", "b"], sort=False).d.agg(["mean", lambda x: int((x > 0).sum())]).reset_index(); print("4 reference sensitivity:"); print(T.round(5).to_string())

# 5. budget accounting: work of the decomposition and of the charged search, in aggregate policies scored
per_call = 2*7*(len(M.T0_GRID) + 17); rows = []
budget = {("main", 5): 2000, ("main", 10): 3000, ("main", 20): 4000, ("main", 50): 5000, ("hard", 20): 4000, ("hard", 50): 5000, ("hard", 100): 6000, ("hard", 200): 8000}
for setn, sizes, cap in [("main", {5: 101, 10: 111, 20: 121, 50: 131}, 0.7), ("hard", {20: 221, 50: 251, 100: 301, 200: 401}, 0.5)]:
    for N, s0 in sizes.items():
        for i in range(s0, s0+5):
            nL = len(S2.budget_levels(M.make_instance(N, i, cap_frac=cap))); f = f"runs/v2_N{N}_i{i}_lagdec_r0.npz" if setn == "main" else f"runs/v5_N{N}_i{i}_decomposition_r0.npz"
            rows.append(dict(set=setn, N=N, inst=i, combos=nL, dec_policies=nL*12*2*7*len(M.T0_GRID), dec_time=float(np.load(f)["time"]), budget=budget[(setn, N)], budget_policies=budget[(setn, N)]*per_call))
A = pd.DataFrame(rows); A["dec_share_of_policy_work"] = A.dec_policies/(A.dec_policies + A.budget_policies); A.to_csv("audit_budget_accounting.csv", index=False)
print("5 budget: %d aggregate policies per decoder call; decomposition %d-%d policies per instance, %.0f-%.0f%% of all policy scoring" % (per_call, A.dec_policies.min(), A.dec_policies.max(), 100*A.dec_share_of_policy_work.min(), 100*A.dec_share_of_policy_work.max()))
print("AUDIT CHECKS DONE")
