"""Final method runs.
(1) Final hybrid (decomposition seed + hyper-heuristic with the 13 problem-specific LLHs, random selection) on the
    main instances (N = 5, 10, 20, 50; 10 seeds).
(2) Ablation of the final hybrid: without the price-guided moves, and without the decomposition seed, on the main
    50-item instances (10 seeds) and the hard 100-item instances (3 seeds).
(3) Managerial sweeps with the final hybrid (five 10-item instances, 3 seeds, 2,000 evaluations).
Usage: python3 run_final.py (then python3 analyse_final.py).
NOTE (audit, 24 Dec 2026): E0 saved in the fin_man_* files is decoded under each run's own parameters and is not used for
reporting. The price_gap jobs are superseded by audit_pricegap_fixed.py: make_instance recalibrates the allowance, capacity
and technology costs at each gap's prices, so these jobs do not vary the gap alone. Settings below are unchanged."""
import sys, os, time, csv, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S, mi_solvers2 as S2
from multiprocessing import Pool
import importlib.util
def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
rv3, rv5 = _load("run_v3"), _load("run_v5")
OUT = os.path.join(HERE, "runs"); BUDGET = {5: 2000, 10: 3000, 20: 4000, 50: 5000}; SEEDS0 = {5: 101, 10: 111, 20: 121, 50: 131}
LLHS = rv5.LLHS3; PRICE = {3, 4}                                  # N4 price-guided technology, N5 allowance move

def final_hybrid(inst, budget, seed=0, llhs=LLHS, seeded=True):
    """returns the final front and the decisions of its max-profit point"""
    t = time.time(); Fd, Ed = rv3.decomposition_front(inst) if seeded else (np.empty((0, 2)), [])
    rng = np.random.default_rng(seed); P = S2.Problem2(inst, budget); S.initial_box(P, inst["seed"]); P.info = {}
    sel = S.RandomSel(len(llhs), rng); A = S.Archive(); P.archive = A
    if seeded:
        pick = np.unique(np.round(np.linspace(0, len(Ed) - 1, min(rv3.NSEED, len(Ed)))).astype(int))
        for x in pick:
            kidx, lvl, a = Ed[x]; s = (kidx.astype(int).copy(), lvl.astype(int).copy(), int(a)); A.add(P.evaluate(s), s)
            if P.done(): break
    else:
        for _ in range(10):
            s = P.random_solution(rng); A.add(P.evaluate(s), s)
    cur = A.S[rng.integers(len(A.S))]; st = {"x": None, "imp": False, "last": -1}
    while not P.done():
        a = sel.choose(st); s2 = llhs[a](cur, P, rng); f2 = P.evaluate(s2); entered = A.add(f2, s2)
        if entered or rng.random() < 0.1: cur = s2 if entered else A.S[rng.integers(len(A.S))]
        st = {"x": None, "imp": entered, "last": a}
    Fa = np.array(A.F) if len(A.F) else np.empty((0, 2)); Fall = np.vstack([Fa, Fd]); Sall = list(A.S) + list(Ed)
    keep = rv3.nd_idx(Fall); i = int(np.argmin(Fall[:, 0])); s = Sall[i]
    return dict(F=Fall[keep], time=time.time() - t, evals=P.evals, best_profit=-Fall[i, 0], best_E=Fall[i, 1],
                best_l=np.asarray(s[1], int), best_k=S.KSET[np.asarray(s[0], int)], min_E=Fall[:, 1].min(),
                profit_at_min_E=-Fall[np.argmin(Fall[:, 1]), 0])

MAN_INSTS, MAN_SEEDS, MAN_B = [111, 112, 113, 114, 115], [0, 1, 2], 2000
def man_jobs():
    J = []
    for kf in [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.2]:
        for cb, cs, tag in [(0.12, 0.08, "allowance_unequal"), (0.10, 0.10, "allowance_equal")]:
            J += [(tag, kf, i, r, dict(cb=cb, cs=cs, K_frac=kf)) for i in MAN_INSTS for r in MAN_SEEDS]
    for gap in [0.0, 0.02, 0.04, 0.06, 0.08]:
        J += [("price_gap", gap, i, r, dict(cb=0.10 + gap/2, cs=0.10 - gap/2, K_frac=0.9)) for i in MAN_INSTS for r in MAN_SEEDS]
    for bf in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        J += [("tech_budget", bf, i, r, dict(budget_frac=bf)) for i in MAN_INSTS for r in MAN_SEEDS]
    for cf in [0.5, 0.6, 0.7, 0.85, 1.0]:
        J += [("capacity", cf, i, r, dict(cap_frac=cf)) for i in MAN_INSTS for r in MAN_SEEDS]
    return J

def one(job):
    kind = job[0]
    if kind == "man":
        _, exp, val, i, r, kw = job; fn = os.path.join(OUT, f"fin_man_{exp}_{val}_i{i}_r{r}.npz")
        if os.path.exists(fn): return fn
        inst = M.make_instance(10, i, **kw); res = final_hybrid(inst, MAN_B, seed=r)
        E0 = M.decode(inst, np.ones(10, int), np.zeros(3, int), 0.0)["E"]
        np.savez(fn, **res, K=inst["K"], E0=E0, G=inst["cost"][np.arange(3), res["best_l"]].sum()); return fn
    _, tag, N, i, r, hard = job; fn = os.path.join(OUT, f"fin_{tag}_N{N}_i{i}_r{r}.npz")
    if os.path.exists(fn): return fn
    inst = rv5.hard_instance(N, i) if hard else M.make_instance(N, i); B = rv5.HARD[N][1] if hard else BUDGET[N]
    base = tag.replace("-hard", "")
    if base == "hybrid": res = final_hybrid(inst, B, seed=r)
    elif base == "noprice": res = final_hybrid(inst, B, seed=r, llhs=[h for a, h in enumerate(LLHS) if a not in PRICE])
    else: res = final_hybrid(inst, B, seed=r, seeded=False)
    np.savez(fn, **res); return fn

if __name__ == "__main__":
    J = [("run", "hybrid", N, i, r, False) for N, s0 in SEEDS0.items() for i in range(s0, s0 + 5) for r in range(10)]
    for tag in ("noprice", "noseed"):
        J += [("run", tag, 50, i, r, False) for i in range(131, 136) for r in range(10)]
        J += [("run", tag + "-hard", 100, i, r, True) for i in range(301, 306) for r in range(3)]
    J += [("man", *m) for m in man_jobs()]
    pri = lambda j: (0 if (j[0] == "run" and j[1] == "hybrid") else 1 if j[0] == "man" else 2, -(j[2] if j[0] == "run" else 10))
    J.sort(key=pri)                      # main hybrid first, then managerial sweeps, then the ablation
    with Pool(3) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 50 == 0: print(f"final {k}/{len(J)}", flush=True)
    print("FINAL DONE", flush=True)
