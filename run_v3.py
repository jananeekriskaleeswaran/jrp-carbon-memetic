"""Seeded hybrid: the Lagrangian decomposition builds a starting front, then the hyper-heuristic with the
problem-specific LLHs (random selection) improves it under the same evaluation budget as every other method.
The final front is the non-dominated union of the archive and the decomposition front; reported time includes
the decomposition. Usage: python3 run_v3.py (then python3 analyse2.py)."""
import sys, os, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S, mi_solvers2 as S2
from multiprocessing import Pool
OUT = os.path.join(HERE, "runs"); BUDGET = {5: 2000, 10: 3000, 20: 4000, 50: 5000}; SEEDS0 = {5: 101, 10: 111, 20: 121, 50: 131}
NSEED = 60                                                    # decomposition points used to seed the archive

def nd_idx(F):
    o = np.lexsort((F[:, 1], F[:, 0])); keep = []; best = np.inf
    for i in o:
        if F[i, 1] < best - 1e-9: keep.append(i); best = F[i, 1]
    return np.array(keep, int)

def decomposition_front(inst):
    tab = S2.item_tables(inst); F, E = [], []
    for lvl in S2.budget_levels(inst):
        for a, mu in enumerate(S.MUS):
            bf, be = [], []
            for q in (inst["cs"], inst["cb"]):
                for nu in S2.NUG:
                    prof, Em, cap, j = S2.lagrangian_choice(inst, tab, lvl, mu, q, nu)
                    for i in np.where(cap <= inst["W"]*(1+1e-9))[0]:
                        bf.append((-prof[i], Em[i])); be.append((j[i] // S2.nF, lvl.copy(), a))
            if bf:
                bf = np.array(bf); k = nd_idx(bf); F.append(bf[k]); E += [be[x] for x in k]
    F = np.vstack(F); k = nd_idx(F)
    return F[k], [E[x] for x in k]

def hybrid(inst, budget, selector="random", seed=0):
    t = time.time(); Fd, Ed = decomposition_front(inst)
    rng = np.random.default_rng(seed); P = S2.Problem2(inst, budget); ideal, nadir = S.initial_box(P, inst["seed"]); P.info = {}
    sel = {"random": S.RandomSel(len(S2.LLHS2), rng), "swucb": S.SWUCB(len(S2.LLHS2), rng)}[selector]
    A = S.Archive(); P.archive = A
    pick = np.unique(np.round(np.linspace(0, len(Ed) - 1, min(NSEED, len(Ed)))).astype(int))
    for x in pick:
        kidx, lvl, a = Ed[x]; s = (kidx.astype(int).copy(), lvl.astype(int).copy(), int(a)); A.add(P.evaluate(s), s)
        if P.done(): break
    cur = A.S[rng.integers(len(A.S))]; hv = S.hv2d(A.F, ideal, nadir); st = {"x": None, "imp": False, "last": -1}; usage = np.zeros(len(S2.LLHS2))
    while not P.done():
        a = sel.choose(st); usage[a] += 1
        s2 = S2.LLHS2[a](cur, P, rng); f2 = P.evaluate(s2)
        entered = A.add(f2, s2); hv2 = S.hv2d(A.F, ideal, nadir); r = 100*(hv2 - hv) + (0.05 if entered else 0.0); hv = hv2
        if entered or rng.random() < 0.1: cur = s2 if entered else A.S[rng.integers(len(A.S))]
        nst = {"x": None, "imp": entered, "last": a}; sel.update(a, r, st, nst); st = nst
    Fa = np.array(A.F) if len(A.F) else np.empty((0, 2)); Fall = np.vstack([Fa, Fd])
    return dict(F=Fall[nd_idx(Fall)], time=time.time() - t, evals=P.evals, usage=usage, n_seeded=len(pick), n_dec=len(Fd))

def one(job):
    N, i, r = job; fn = os.path.join(OUT, f"v3_N{N}_i{i}_hyb-random_r{r}.npz")
    if os.path.exists(fn): return fn
    res = hybrid(M.make_instance(N, i), BUDGET[N], "random", seed=r); np.savez(fn, **res); return fn

if __name__ == "__main__":
    J = sorted([(N, i, r) for N, s0 in SEEDS0.items() for i in range(s0, s0 + 5) for r in range(10)], key=lambda j: -j[0])
    with Pool(3) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 25 == 0: print(f"v3 {k}/{len(J)}", flush=True)
    print("V3 DONE", flush=True)
