"""Decomposition-seeded memetic NSGA-II (design fixed 25 Dec 2026 before any test).
Identical to run_v4.nsga2_seeded (same seed front, population 40, crossover, mutation, archive, budget), except that
each child, with probability P_LS = 0.2, receives one model-derived move drawn uniformly from MOVES before it is
evaluated: item best response at the decoder's capacity multipliers (N1), a capacity-multiplier step with best
response (N2), the price-guided technology move from the trading-regime result (N4), a technology step followed by
best response (D2) and an emissions-weight step followed by best response (D3). Every decode and best response is
charged to the budget.
Budget fix (26 Dec 2026): pending children are counted before more are made, a move is applied only if its cost
still fits, and evaluation stops at the budget, so a run never exceeds its budget (v1 overshot by 0.5-1.3%)."""
import os, sys, time, numpy as np, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_solvers as S, mi_solvers2 as S2
def _load(n):
    sp = importlib.util.spec_from_file_location(n, os.path.join(HERE, n + ".py")); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
R4, R5, R3 = _load("run_v4"), _load("run_v5"), _load("run_v3")
P_LS = 0.2
MOVES = [S2.N1_best_response, S2.N2_capacity_step, S2.N4_price_guided_tech, R5.D2_tech_then_respond, R5.D3_weight_then_respond]

def memetic_nsga2(inst, budget, seed=0, pop=40):
    t = time.time(); Fd, Ed = R3.decomposition_front(inst)
    rng = np.random.default_rng(seed); P = S2.Problem2(inst, budget); P.info = {}; N = P.N; pm = 1.0/(N+4); A = S.Archive(); P.archive = A
    pick = np.unique(np.round(np.linspace(0, len(Ed) - 1, min(R3.NSEED, len(Ed)))).astype(int))
    X = [(Ed[x][0].astype(int).copy(), Ed[x][1].astype(int).copy(), int(Ed[x][2])) for x in pick]
    while len(X) < pop: X.append(P.random_solution(rng))
    F = [P.evaluate(x) for x in X]
    for x, f in zip(X, F): A.add(f, x)
    rank, cd = R4.rank_crowd(F); o = sorted(range(len(X)), key=lambda i: (rank[i], -cd[i]))[:pop]
    X = [X[i] for i in o]; F = [F[i] for i in o]; rank, cd = R4.rank_crowd(F)
    while not P.done():
        kids = []
        while len(kids) < pop and P.evals + len(kids) < P.budget:
            def tour():
                i, j = rng.integers(pop, size=2)
                return X[i] if (rank[i], -cd[i]) < (rank[j], -cd[j]) else X[j]
            c = R4._child(tour(), tour(), rng, N, pm, P)
            # a move costs at most two charged calls (one best response, one decode of the child it reads)
            if rng.random() < P_LS and P.evals + len(kids) + 3 <= P.budget: c = MOVES[rng.integers(len(MOVES))](c, P, rng)
            kids.append(c)
        KF = []
        for c in kids:
            if P.evals >= P.budget: break
            KF.append(P.evaluate(c))
        kids = kids[:len(KF)]
        for c, f in zip(kids, KF): A.add(f, c)
        X2 = X + kids; F2 = F + KF; r2, c2 = R4.rank_crowd(F2)
        o = sorted(range(len(X2)), key=lambda i: (r2[i], -c2[i]))[:pop]
        X = [X2[i] for i in o]; F = [F2[i] for i in o]; rank, cd = R4.rank_crowd(F)
    Fa = np.array(A.F) if len(A.F) else np.empty((0, 2)); Fall = np.vstack([Fa, Fd])
    return dict(F=Fall[R3.nd_idx(Fall)], time=time.time() - t, evals=P.evals)
