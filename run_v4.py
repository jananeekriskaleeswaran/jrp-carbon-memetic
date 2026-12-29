"""Extra comparators: NSGA-II seeded with the same decomposition front as the hybrid, and MOEA/D (Tchebycheff,
unseeded). Same encoding, decoder, archive and evaluation budget as every other method.
Usage: python3 run_v4.py (then python3 analyse2.py)."""
import sys, os, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mi_model as M, mi_solvers as S
from mi_solvers import Problem, Archive, initial_box, dominates, NK, NL, NMU
from multiprocessing import Pool
import importlib.util
spec = importlib.util.spec_from_file_location("rv3", os.path.join(HERE, "run_v3.py")); rv3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(rv3)
OUT = os.path.join(HERE, "runs"); BUDGET = {5: 2000, 10: 3000, 20: 4000, 50: 5000}; SEEDS0 = {5: 101, 10: 111, 20: 121, 50: 131}

def _child(a, b, rng, N, pm, P):
    mk = rng.random(N) < 0.5; ml = rng.random(3) < 0.5
    k = np.where(mk, a[0], b[0]).copy(); l = np.where(ml, a[1], b[1]).copy(); m = a[2] if rng.random() < 0.5 else b[2]
    mut = rng.random(N) < pm; k[mut] = rng.integers(0, NK, mut.sum())
    mut = rng.random(3) < pm*2; l[mut] = rng.integers(0, NL, mut.sum())
    if rng.random() < 0.2: m = int(np.clip(m + rng.integers(-2, 3), 0, NMU-1))
    return P.repair((k, l, int(m)))

def rank_crowd(F):
    F = np.array(F); n = len(F); dom = [set() for _ in range(n)]; cnt = np.zeros(n, int)
    for i in range(n):
        for j in range(n):
            if i != j and dominates(F[i], F[j]): dom[i].add(j)
            elif i != j and dominates(F[j], F[i]): cnt[i] += 1
    cur = [i for i in range(n) if cnt[i] == 0]; rank = np.zeros(n, int); r = 0
    while cur:
        nxt = []
        for i in cur:
            rank[i] = r
            for j in dom[i]:
                cnt[j] -= 1
                if cnt[j] == 0: nxt.append(j)
        cur = nxt; r += 1
    cd = np.zeros(n); Fz = np.where(np.isfinite(F), F, 1e12)
    for rr in range(r):
        idx = np.flatnonzero(rank == rr)
        for mm in range(2):
            o = idx[np.argsort(Fz[idx, mm])]; cd[o[0]] = cd[o[-1]] = np.inf
            span = Fz[o[-1], mm] - Fz[o[0], mm] or 1
            for q in range(1, len(o)-1): cd[o[q]] += (Fz[o[q+1], mm] - Fz[o[q-1], mm])/span
    return rank, cd

def nsga2_seeded(inst, budget, seed=0, pop=40):
    """NSGA-II as in mi_solvers.nsga2, but the 60 decomposition points used by the hybrid are decoded first and the
    best 40 by rank and crowding form the initial population; final front = archive united with decomposition front"""
    t = time.time(); Fd, Ed = rv3.decomposition_front(inst)
    rng = np.random.default_rng(seed); P = Problem(inst, budget); initial_box(P, inst["seed"]); N = P.N; pm = 1.0/(N+4); A = Archive()
    pick = np.unique(np.round(np.linspace(0, len(Ed) - 1, min(rv3.NSEED, len(Ed)))).astype(int))
    X = [(Ed[x][0].astype(int).copy(), Ed[x][1].astype(int).copy(), int(Ed[x][2])) for x in pick]
    while len(X) < pop: X.append(P.random_solution(rng))
    F = [P.evaluate(x) for x in X]
    for x, f in zip(X, F): A.add(f, x)
    rank, cd = rank_crowd(F); o = sorted(range(len(X)), key=lambda i: (rank[i], -cd[i]))[:pop]
    X = [X[i] for i in o]; F = [F[i] for i in o]; rank, cd = rank_crowd(F)
    while not P.done():
        kids = []
        while len(kids) < pop and P.evals + len(kids) < P.budget:
            def tour():
                i, j = rng.integers(pop, size=2)
                return X[i] if (rank[i], -cd[i]) < (rank[j], -cd[j]) else X[j]
            kids.append(_child(tour(), tour(), rng, N, pm, P))
        KF = [P.evaluate(c) for c in kids]
        for c, f in zip(kids, KF): A.add(f, c)
        X2 = X + kids; F2 = F + KF; r2, c2 = rank_crowd(F2)
        o = sorted(range(len(X2)), key=lambda i: (r2[i], -c2[i]))[:pop]
        X = [X2[i] for i in o]; F = [F2[i] for i in o]; rank, cd = rank_crowd(F)
    Fa = np.array(A.F) if len(A.F) else np.empty((0, 2)); Fall = np.vstack([Fa, Fd])
    return dict(F=Fall[rv3.nd_idx(Fall)], time=time.time() - t, evals=P.evals)

def moead(inst, budget, seed=0, pop=40, T=10, nr=2):
    """MOEA/D with the Tchebycheff function on objectives scaled by the common normalisation box; 40 uniform weight
    vectors, neighbourhoods of 10, at most 2 replacements per child; same variation operators as NSGA-II"""
    t = time.time(); rng = np.random.default_rng(seed); P = Problem(inst, budget); ideal, nadir = initial_box(P, inst["seed"])
    N = P.N; pm = 1.0/(N+4); A = Archive(); span = nadir - ideal
    W = np.column_stack((np.linspace(0, 1, pop), 1 - np.linspace(0, 1, pop))); W = np.maximum(W, 1e-6)
    B = np.argsort(((W[:, None, :] - W[None, :, :])**2).sum(2), axis=1)[:, :T]
    X = [P.random_solution(rng) for _ in range(pop)]; F = [np.array(P.evaluate(x)) for x in X]
    for x, f in zip(X, F): A.add(tuple(f), x)
    z = np.min([f for f in F if np.isfinite(f[0])], axis=0)
    g = lambda f, w: np.inf if not np.isfinite(f[0]) else np.max(w*np.abs((f - z)/span))
    while not P.done():
        for i in rng.permutation(pop):
            if P.done(): break
            a, b = rng.choice(B[i], 2, replace=False); c = _child(X[a], X[b], rng, N, pm, P); fc = np.array(P.evaluate(c))
            A.add(tuple(fc), c)
            if not np.isfinite(fc[0]): continue
            z = np.minimum(z, fc); done = 0
            for j in rng.permutation(B[i]):
                if g(fc, W[j]) <= g(F[j], W[j]): X[j], F[j] = c, fc; done += 1
                if done >= nr: break
    return dict(F=np.array(A.F), time=time.time() - t, evals=P.evals)

def one(job):
    N, i, s, r = job; fn = os.path.join(OUT, f"v4_N{N}_i{i}_{s}_r{r}.npz")
    if os.path.exists(fn): return fn
    inst = M.make_instance(N, i)
    res = nsga2_seeded(inst, BUDGET[N], seed=r) if s == "nsga2-seeded" else moead(inst, BUDGET[N], seed=r)
    np.savez(fn, **res); return fn

if __name__ == "__main__":
    J = sorted([(N, i, s, r) for N, s0 in SEEDS0.items() for i in range(s0, s0 + 5) for s in ("nsga2-seeded", "moead") for r in range(10)], key=lambda j: -j[0])
    with Pool(3) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 50 == 0: print(f"v4 {k}/{len(J)}", flush=True)
    print("V4 DONE", flush=True)
