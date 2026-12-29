"""Harder instances and an improved hybrid.
Hard set: N = 20, 50, 100, 200 items, warehouse capacity 50% of baseline peak stock (70% in the main set), five instances
each (seeds 221-225, 251-255, 301-305, 401-405), budgets 4000, 5000, 6000, 8000 decoder calls.
Improved hybrid (hyb2): the hybrid of run_v3.py with four further LLHs that move the decomposition's own settings and
re-solve every item at once: a random capacity-multiplier jump, a technology change followed by item best response,
a weight change followed by item best response, and a bisection on the capacity multiplier that finds the smallest
penalty giving a capacity-feasible best response.
Methods: decomposition (once per instance), hybrid (run_v3), hyb2, NSGA-II seeded with the same decomposition points.
Usage: python3 run_v5.py (then python3 analyse3.py)."""
import sys, os, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S, mi_solvers2 as S2
from multiprocessing import Pool
import importlib.util
def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
rv3, rv4 = _load("run_v3"), _load("run_v4")
OUT = os.path.join(HERE, "runs"); HARD = {20: (221, 4000), 50: (251, 5000), 100: (301, 6000), 200: (401, 8000)}; CAP = 0.5; NRUN = 5

def hard_instance(N, i): return M.make_instance(N, i, cap_frac=CAP)

def _br_at(s, P, lvl, mu_idx, nus):
    c = (s[0].copy(), lvl.copy(), int(mu_idx)); b = S2._best_response(c, P, nus); c[0][:] = b[1]; return c, b

def D1_multiplier_jump(s, P, rng):
    """item best response at a capacity multiplier drawn log-normally around the current one"""
    nu = P.nu*float(np.exp(rng.normal(0, 1.0))); c, b = _br_at(s, P, s[1], s[2], [nu])
    if np.isfinite(b[0]): P.nu = nu
    return c

def D2_tech_then_respond(s, P, rng):
    """change one technology level by one step (repaired to the budget), then item best response"""
    l = s[1].copy(); j = rng.integers(3); l[j] = int(np.clip(l[j] + (1 if rng.random() < 0.5 else -1), 0, S.NL - 1))
    l = P.repair((s[0], l, s[2]))[1]; return _br_at(s, P, l, s[2], S2.NUG)[0]

def D3_weight_then_respond(s, P, rng):
    """change the emissions weight by one or two grid steps, then item best response"""
    m = int(np.clip(s[2] + rng.choice([-2, -1, 1, 2]), 0, S.NMU - 1)); return _br_at(s, P, s[1], m, S2.NUG)[0]

def D4_multiplier_bisection(s, P, rng):
    """bisection on the capacity multiplier for the smallest penalty whose best response is capacity-feasible;
    counts as two evaluations"""
    inst, mu = P.I, S.MUS[s[2]]; lo, hi = 0.0, 50.0; best = None; P.evals += 1
    for _ in range(12):
        nu = 0.5*(lo + hi); feas = False
        for q in (inst["cs"], inst["cb"]):
            prof, E, cap, j = S2.lagrangian_choice(inst, P.tab, s[1], mu, q, nu)
            obj = np.where(cap <= inst["W"]*(1 + 1e-9), prof - mu*E, -np.inf); i = int(np.argmax(obj))
            if np.isfinite(obj[i]):
                feas = True
                if best is None or obj[i] > best[0]: best = (obj[i], j[i] // S2.nF, nu)
        if feas: hi = nu
        else: lo = nu
    c = (s[0].copy(), s[1].copy(), int(s[2]))
    if best is not None: c[0][:] = best[1]; P.nu = best[2]
    return c

LLHS3 = S2.LLHS2 + [D1_multiplier_jump, D2_tech_then_respond, D3_weight_then_respond, D4_multiplier_bisection]

def hybrid_general(inst, budget, llhs, seed=0):
    t = time.time(); Fd, Ed = rv3.decomposition_front(inst)
    rng = np.random.default_rng(seed); P = S2.Problem2(inst, budget); ideal, nadir = S.initial_box(P, inst["seed"]); P.info = {}
    sel = S.RandomSel(len(llhs), rng); A = S.Archive(); P.archive = A
    pick = np.unique(np.round(np.linspace(0, len(Ed) - 1, min(rv3.NSEED, len(Ed)))).astype(int))
    for x in pick:
        kidx, lvl, a = Ed[x]; s = (kidx.astype(int).copy(), lvl.astype(int).copy(), int(a)); A.add(P.evaluate(s), s)
        if P.done(): break
    cur = A.S[rng.integers(len(A.S))]; usage = np.zeros(len(llhs)); st = {"x": None, "imp": False, "last": -1}
    while not P.done():
        a = sel.choose(st); usage[a] += 1
        s2 = llhs[a](cur, P, rng); f2 = P.evaluate(s2); entered = A.add(f2, s2)
        if entered or rng.random() < 0.1: cur = s2 if entered else A.S[rng.integers(len(A.S))]
        st = {"x": None, "imp": entered, "last": a}
    Fa = np.array(A.F) if len(A.F) else np.empty((0, 2)); Fall = np.vstack([Fa, Fd])
    return dict(F=Fall[rv3.nd_idx(Fall)], time=time.time() - t, evals=P.evals, usage=usage)

def one(job):
    N, i, s, r = job; fn = os.path.join(OUT, f"v5_N{N}_i{i}_{s}_r{r}.npz")
    if os.path.exists(fn): return fn
    inst = hard_instance(N, i); B = HARD[N][1]
    if s == "decomposition":
        t = time.time(); F, _ = rv3.decomposition_front(inst); res = dict(F=F, time=time.time() - t, evals=0)
    elif s == "hyb-random": res = hybrid_general(inst, B, S2.LLHS2, seed=r)
    elif s == "hyb2-random": res = hybrid_general(inst, B, LLHS3, seed=r)
    else: res = rv4.nsga2_seeded(inst, B, seed=r)
    np.savez(fn, **res); return fn

if __name__ == "__main__":
    J = []
    for N, (s0, B) in HARD.items():
        for i in range(s0, s0 + 5):
            J.append((N, i, "decomposition", 0))
            J += [(N, i, s, r) for s in ("hyb-random", "hyb2-random", "nsga2-seeded") for r in range(NRUN)]
    J.sort(key=lambda j: -j[0])
    with Pool(3) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 20 == 0: print(f"v5 {k}/{len(J)}", flush=True)
    print("V5 DONE", flush=True)
