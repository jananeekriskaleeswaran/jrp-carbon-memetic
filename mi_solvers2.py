"""Problem-specific low-level heuristics (LLHs), Lagrangian decomposition and dual bounds.
Same encoding, archive, budget and selectors as mi_solvers.py:
solution = (kidx[N] in 0..3 -> k in {1,2,4,8}, lvl[3] in 0..4, midx in 0..len(MUS)-1).

The structure used: for fixed technology levels, base cycle T0, permit price branch q and capacity
multiplier nu, the scalarised objective profit - mu*E separates by item, so each item's order multiple
and backlog fraction can be chosen independently. Items interact only through warehouse capacity."""
import itertools, time, numpy as np
import mi_model as M, mi_solvers as S
from mi_solvers import KSET, MUS, NK, NL, NMU, Archive, hv2d, initial_box, _cp, RandomSel, SWUCB

T0G, FG, NUG = M.T0_GRID, M.F_GRID, M.NU_GRID
nT, nF = len(T0G), len(FG)

def item_tables(inst):
    """per (T0 row, k-and-f option, item): operating profit rate, emission-rate parts, capacity use"""
    N = inst["N"]
    T = np.broadcast_to(T0G[:, None, None, None]*KSET[None, :, None, None], (nT, NK, nF, N))
    ts = FG[None, None, :, None]*T
    Sx, Q, Qpos, X, SA = M.item_q(T, ts, inst["D0"], inst["lam"], inst["th"])
    sh = (nT, NK*nF, N)
    return dict(ops=((inst["p"]*Sx - inst["c"]*Q - inst["h"]*X - inst["s"]*SA - inst["a"])/T).reshape(sh),
                ea=(inst["ea"]/T).reshape(sh), ec=(inst["ec"]*Q/T).reshape(sh), eh=(inst["eh"]*X/T).reshape(sh),
                wq=(inst["w"]*Qpos).reshape(sh))

def lagrangian_choice(inst, tab, lvl, mu, q, nu):
    """for every T0 row: each item's best (k, f) under (q, nu); returns true profit, E, capacity and choices"""
    r = inst["red"][np.arange(3), lvl]
    Ei = (1-r[0])*tab["ea"] + (1-r[2])*tab["ec"] + (1-r[1])*tab["eh"]
    j = (tab["ops"] - (q+mu)*Ei - nu*tab["wq"]).argmax(1)[:, None, :]          # (nT,1,N)
    g = lambda A: np.take_along_axis(A, j, 1)[:, 0]
    E = (1-r[0])*inst["eA0"]/T0G + g(Ei).sum(1)
    trade = np.where(E > inst["K"], inst["cb"]*(E-inst["K"]), -inst["cs"]*(inst["K"]-E))
    G = inst["cost"][np.arange(3), lvl].sum()
    prof = g(tab["ops"]).sum(1) - inst["A0"]/T0G - G - trade
    return prof, E, g(tab["wq"]).sum(1), j[:, 0, :]                            # j: (nT,N) option index = k*nF + f

def budget_levels(inst):
    return [np.array(l) for l in itertools.product(range(NL), repeat=3) if M.budget_ok(inst, np.array(l))]

# ---------------- standalone decomposition and dual bounds ----------------
def lagdec(inst, mus=MUS, keep_choices=False):
    """every (technology combination, weight, price branch, capacity multiplier, T0 row) gives one candidate;
    returns all capacity-feasible candidates (-profit, E) and, optionally, their decision vectors"""
    tab = item_tables(inst); out, dec = [], []
    for lvl in budget_levels(inst):
        for mu in mus:
            for q in (inst["cs"], inst["cb"]):
                for nu in NUG:
                    prof, E, cap, j = lagrangian_choice(inst, tab, lvl, mu, q, nu)
                    ok = cap <= inst["W"]*(1+1e-9)
                    if ok.any():
                        out.append(np.column_stack((-prof[ok], E[ok])))
                        if keep_choices: dec += [(lvl, T0G[i], j[i]) for i in np.where(ok)[0]]
    F = np.vstack(out)
    return (F, dec) if keep_choices else F

def dual_bounds(inst, mus=MUS, qs=None, nus=None):
    """upper bound on max(profit - mu*E) over the grid-discretised problem, for each mu (weak duality:
    -tau(E) <= -q(E-K) for every q in [cs, cb]; capacity relaxed with nu >= 0)"""
    tab = item_tables(inst); L = budget_levels(inst)
    qs = np.linspace(inst["cs"], inst["cb"], 5) if qs is None else qs
    nus = np.concatenate(([0.0], np.geomspace(0.01, 20, 40))) if nus is None else nus
    UB = np.full(len(mus), np.inf)
    for a, mu in enumerate(mus):
        for q in qs:
            for nu in nus:
                best = -np.inf
                for lvl in L:
                    r = inst["red"][np.arange(3), lvl]
                    Ei = (1-r[0])*tab["ea"] + (1-r[2])*tab["ec"] + (1-r[1])*tab["eh"]
                    v = (tab["ops"] - (q+mu)*Ei - nu*tab["wq"]).max(1).sum(1)
                    v = v - inst["A0"]/T0G - (q+mu)*(1-r[0])*inst["eA0"]/T0G
                    best = max(best, v.max() - inst["cost"][np.arange(3), lvl].sum() + q*inst["K"] + nu*inst["W"])
                UB[a] = min(UB[a], best)
    return UB

# ---------------- problem with decode information ----------------
class Problem2(S.Problem):
    """as S.Problem, but keeps each decode's continuous decisions for the structure-aware LLHs"""
    def __init__(self, inst, budget, box=None):
        super().__init__(inst, budget, box); self.info = {}; self.tab = item_tables(inst); self.nu = 0.15; self.archive = None
    def evaluate(self, s):
        key = (s[0].tobytes(), s[1].tobytes(), int(s[2]))
        if key in self.cache: return self.cache[key]
        self.evals += 1
        r = M.decode(self.I, KSET[s[0]], s[1], MUS[s[2]])
        f = (-r["profit"], r["E"]) if r["feasible"] else (np.inf, np.inf)
        self.cache[key] = f; self.info[key] = r
        return f
    def get(self, s):
        self.evaluate(s); return self.info.get((s[0].tobytes(), s[1].tobytes(), int(s[2])))

def _best_response(s, P, nus):
    """re-choose every item's order multiple by the Lagrangian rule; counts as one evaluation (its cost is
    about that of one decoder call); returns the best capacity-feasible choice by the true weighted objective"""
    P.evals += 1; inst, mu = P.I, MUS[s[2]]; best = None
    for q in (inst["cs"], inst["cb"]):
        for nu in nus:
            prof, E, cap, j = lagrangian_choice(inst, P.tab, s[1], mu, q, nu)
            obj = np.where(cap <= inst["W"]*(1+1e-9), prof - mu*E, -np.inf); i = int(np.argmax(obj))
            if np.isfinite(obj[i]) and (best is None or obj[i] > best[0]): best = (obj[i], j[i] // nF, cap[i], nu)
            elif best is None: best = (-np.inf, j[i] // nF, cap[i], nu)
    return best

def N1_best_response(s, P, rng):
    """item best response at the decoder's capacity multipliers"""
    b = _best_response(s, P, NUG); c = _cp(s); c[0][:] = b[1]; return c

def N2_capacity_step(s, P, rng):
    """subgradient step on a continuous capacity multiplier, then item best response at it"""
    b = _best_response(s, P, [P.nu]); c = _cp(s); c[0][:] = b[1]
    P.nu = P.nu*2.0 if (not np.isfinite(b[0]) or b[2] > P.I["W"]) else max(P.nu*0.7, 1e-3)
    return c

def N3_capacity_pressure(s, P, rng):
    """capacity binding: shorten the cycle of the item using most space per unit of operating profit;
    capacity slack: lengthen the cycle of the item using least"""
    r = P.get(s); c = _cp(s)
    if r is None or not r["feasible"]: c[0][rng.integers(P.N)] = 0; return c
    k = KSET[s[0]]; T = r["T0"]*k; ts = r["F"]*T
    Sx, Q, Qpos, X, SA = M.item_q(T, ts, P.I["D0"], P.I["lam"], P.I["th"])
    ops = (P.I["p"]*Sx - P.I["c"]*Q - P.I["h"]*X - P.I["s"]*SA - P.I["a"])/T
    ratio = P.I["w"]*Qpos/np.maximum(ops, 1e-9)
    if r["cap_use"] > 0.95*P.I["W"]:
        cand = np.where(s[0] > 0)[0]
        if len(cand): i = cand[np.argmax(ratio[cand])]; c[0][i] -= 1
    else:
        cand = np.where(s[0] < NK-1)[0]
        if len(cand): i = cand[np.argmin(ratio[cand])]; c[0][i] += 1
    return c

def N4_price_guided_tech(s, P, rng):
    """upgrade the source whose next level removes a kg most cheaply if that cost is below the marginal value
    of abatement (buying price for a buyer, selling price for a seller, plus the emissions weight);
    otherwise downgrade the level whose last step costs most per kg above it"""
    r = P.get(s); c = _cp(s)
    if r is None or not r["feasible"]: return S.L9_tech_mv(s, P, rng)
    inst = P.I; price = (inst["cb"] if r["E"] > inst["K"] else inst["cs"]) + MUS[s[2]]
    Ej = M.source_emissions(inst, KSET[s[0]], s[1], r["T0"], r["F"]); up, dn = [], []
    for j in range(3):
        l = s[1][j]
        if l < NL-1: up.append(((inst["cost"][j, l+1]-inst["cost"][j, l])/max((inst["red"][j, l+1]-inst["red"][j, l])*Ej[j], 1e-9), j))
        if l > 0: dn.append(((inst["cost"][j, l]-inst["cost"][j, l-1])/max((inst["red"][j, l]-inst["red"][j, l-1])*Ej[j], 1e-9), j))
    up = [u for u in up if u[0] < price]; dn = [d for d in dn if d[0] > price]
    if up: c[1][min(up)[1]] += 1; return P.repair(c)
    if dn: c[1][max(dn)[1]] -= 1; return c
    return S.L9_tech_mv(s, P, rng)

def N5_allowance_move(s, P, rng):
    """steer emissions toward the allowance: raise the emissions weight for a buyer, lower it for a seller"""
    r = P.get(s); c = _cp(s)
    if r is None or not r["feasible"]: return c
    m = s[2] + (1 if r["E"] > P.I["K"] else -1)
    return (c[0], c[1], int(np.clip(m, 0, NMU-1)))

def N6_deterioration_cycle(s, P, rng):
    """shorten the cycle of an item drawn in proportion to its deterioration-and-holding cost rate;
    with probability 0.3 lengthen the cycle of an item drawn in inverse proportion"""
    I = P.I; sc = I["th"]*(I["c"] + I["h"])*I["D0"]; c = _cp(s)
    if rng.random() < 0.7:
        cand = np.where(s[0] > 0)[0]
        if len(cand): i = rng.choice(cand, p=sc[cand]/sc[cand].sum()); c[0][i] -= 1
    else:
        cand = np.where(s[0] < NK-1)[0]
        if len(cand): w = 1/sc[cand]; i = rng.choice(cand, p=w/w.sum()); c[0][i] += 1
    return c

def N7_gap_weight(s, P, rng):
    """take the archive's largest gap and restart from one end with the emissions weight closest to the
    gap's slope (profit given up per kg avoided)"""
    A = P.archive
    if A is None or len(A.F) < 3: return S.L10_mu_up(s, P, rng)
    F = np.array(A.F); o = np.argsort(F[:, 1]); Fs = F[o]; span = np.maximum(Fs.max(0) - Fs.min(0), 1e-12)
    g = np.hypot(*(np.diff(Fs, axis=0)/span).T); i = int(np.argmax(g))
    slope = abs((Fs[i+1, 0] - Fs[i, 0])/max(Fs[i+1, 1] - Fs[i, 1], 1e-12))
    base = A.S[o[i if rng.random() < 0.5 else i+1]]; c = _cp(base)
    return (c[0], c[1], int(np.argmin(np.abs(MUS - slope))))

def N8_random_k(s, P, rng):
    return S.L1_k_up(s, P, rng) if rng.random() < 0.5 else S.L2_k_down(s, P, rng)

LLHS2 = [N1_best_response, N2_capacity_step, N3_capacity_pressure, N4_price_guided_tech, N5_allowance_move,
         N6_deterioration_cycle, N7_gap_weight, N8_random_k, S.L12_sample]
GROUPS2 = {"decomposition": [0, 1], "capacity": [2], "price": [3, 4], "deterioration": [5], "gap": [6], "generic": [7, 8]}

def hyper_heuristic2(inst, budget, selector="random", seed=0, llh_mask=None, trace_every=100, max_iter=None):
    """selection hyper-heuristic over LLHS2; loop, archive, reward and budget as in mi_solvers.hyper_heuristic"""
    rng = np.random.default_rng(seed); P = Problem2(inst, budget); ideal, nadir = initial_box(P, inst["seed"]); P.info = {}
    allowed = np.arange(len(LLHS2)) if llh_mask is None else np.array(llh_mask)
    sel = {"random": RandomSel(len(allowed), rng), "swucb": SWUCB(len(allowed), rng)}[selector]
    A = Archive(); P.archive = A
    for _ in range(10):
        s = P.random_solution(rng); A.add(P.evaluate(s), s)
    cur = A.S[rng.integers(len(A.S))]; hv = hv2d(A.F, ideal, nadir); trace = []; usage = np.zeros(len(allowed)); it = 0
    st = {"x": None, "imp": False, "last": -1}
    while not P.done() and (max_iter is None or it < max_iter):
        a = sel.choose(st); usage[a] += 1
        s2 = LLHS2[allowed[a]](cur, P, rng); f2 = P.evaluate(s2)
        entered = A.add(f2, s2); hv2 = hv2d(A.F, ideal, nadir)
        r = 100*(hv2 - hv) + (0.05 if entered else 0.0); hv = hv2
        if entered or rng.random() < 0.1: cur = s2 if entered else A.S[rng.integers(len(A.S))]
        nst = {"x": None, "imp": entered, "last": a}; sel.update(a, r, st, nst); st = nst; it += 1
        if it % trace_every == 0: trace.append((P.evals, time.time()-P.t0, hv))
    return dict(F=np.array(A.F), S=A.S, evals=P.evals, time=time.time()-P.t0, trace=trace, usage=usage, box=(ideal, nadir))
