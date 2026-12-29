
"""Multi-item deteriorating inventory, shared annual allowance, unequal permit prices,
discrete green technology menu, warehouse capacity. Vectorised decoder."""
import numpy as np

def item_q(T, ts, D0, lam, th):
    eT, ets = np.exp(lam*T), np.exp(lam*ts)
    S = D0*(eT-1)/lam
    Qpos = D0*np.expm1((th+lam)*ts)/(th+lam)
    Sts = D0*(ets-1)/lam
    X = (Qpos-Sts)/th
    SA = D0*((eT-ets)/lam**2 - (T-ts)*ets/lam)
    Q = Qpos + (S-Sts)
    return S, Q, Qpos, X, SA

SOURCES = ("order", "storage", "purchase")

def source_emissions(inst, k, lvl, T0, F):
    """annual emissions by source (order, storage, purchase) before technology reduction"""
    T = T0*np.asarray(k); ts = F*T
    S,Q,Qpos,X,SA = item_q(T, ts, inst["D0"], inst["lam"], inst["th"])
    return np.array([inst["eA0"]/T0 + (inst["ea"]/T).sum(), (inst["eh"]*X/T).sum(), (inst["ec"]*Q/T).sum()])

KAPPA = np.array([0.0, 0.6, 0.9, 1.3, 1.8])   # cost of a level = KAPPA * (kg it removes at baseline) * 0.10 $/kg

def make_instance(N, seed, cb=0.12, cs=0.08, levels=5, cap_frac=0.7, K_frac=0.8, budget_frac=0.6):
    """Item data drawn around Li et al. (2026). Technology costs are calibrated so that level l of a source pays
    for itself at a carbon price of KAPPA[l]*0.10 $/kg: 0.06, 0.09, 0.13, 0.18 (my pick)."""
    rng = np.random.default_rng(seed)
    it = dict(
        D0=rng.uniform(500,1500,N), lam=rng.uniform(0.1,0.3,N), th=rng.uniform(0.1,0.3,N),
        p=rng.uniform(12,18,N), h=rng.uniform(0.8,1.2,N), s=rng.uniform(0.8,1.5,N),
        a=rng.uniform(20,60,N), ea=rng.uniform(20,60,N), ec=rng.uniform(4,6,N), eh=rng.uniform(2,3,N),
        w=rng.uniform(0.5,1.5,N))
    it["c"] = it["p"]*rng.uniform(0.45,0.6,N)
    red = np.array([[0,.10,.20,.30,.40],[0,.10,.20,.30,.40],[0,.05,.10,.15,.20]])[:, :levels]
    inst = dict(N=N, seed=seed, A0=100.0, eA0=250.0, cb=cb, cs=cs, red=red, cost=np.zeros_like(red),
                Gmax=np.inf, W=np.inf, K=0.0, **it)
    k1, l0 = np.ones(N, int), np.zeros(3, int)
    r = decode(inst, k1, l0, 0.0)
    Ej = source_emissions(inst, k1, l0, r["T0"], r["F"])
    inst["cost"] = KAPPA[None, :levels]*red*Ej[:, None]*0.10
    inst["Gmax"] = budget_frac*inst["cost"][:, -1].sum()
    inst["K"] = K_frac*r["E"]
    inst["W"] = cap_frac*r["cap_use"]
    return inst

T0_GRID = np.geomspace(0.02, 8.0, 60)
F_GRID = np.linspace(0.5, 1.0, 11)
NU_GRID = np.array([0.0, 0.05, 0.15, 0.4, 1.0, 2.5, 6.0])

def _evaluate(inst, k, lvl, T0, F):
    """T0: (M,), F: (M,N) -> profit, E, cap_use, each (M,)"""
    r = inst["red"][np.arange(3), lvl]
    T = T0[:,None]*k[None,:]; ts = F*T
    S,Q,Qpos,X,SA = item_q(T, ts, inst["D0"], inst["lam"], inst["th"])
    ops = (inst["p"]*S - inst["c"]*Q - inst["h"]*X - inst["s"]*SA - inst["a"])/T
    Ei = ((1-r[0])*inst["ea"] + (1-r[2])*inst["ec"]*Q + (1-r[1])*inst["eh"]*X)/T
    E = (1-r[0])*inst["eA0"]/T0 + Ei.sum(1)
    G = inst["cost"][np.arange(3), lvl].sum()
    trade = np.where(E > inst["K"], inst["cb"]*(E-inst["K"]), -inst["cs"]*(inst["K"]-E))
    profit = ops.sum(1) - inst["A0"]/T0 - G - trade
    cap = (inst["w"]*Qpos).sum(1)
    return profit, E, cap

def decode(inst, k, lvl, mu, T0_grid=None, refine=True, F_grid=None):
    """Given discrete choices (k, lvl) and weight mu >= 0, maximise profit - mu*E over T0, f
    subject to capacity. Lagrangian per-item f choice over carbon-price branches and capacity multipliers."""
    k = np.asarray(k); lvl = np.asarray(lvl); N = len(k)
    T0g = T0_GRID if T0_grid is None else T0_grid
    FG = F_GRID if F_grid is None else F_grid
    r = inst["red"][np.arange(3), lvl]
    T = T0g[:,None,None]*k[None,None,:]                 # (nT,1,N)
    ts = FG[None,:,None]*T                          # (nT,nf,N)
    S,Q,Qpos,X,SA = item_q(T, ts, inst["D0"], inst["lam"], inst["th"])
    ops = (inst["p"]*S - inst["c"]*Q - inst["h"]*X - inst["s"]*SA - inst["a"])/T
    Ei = ((1-r[0])*inst["ea"] + (1-r[2])*inst["ec"]*Q + (1-r[1])*inst["eh"]*X)/T
    wq = inst["w"]*Qpos
    best = None
    for q in (inst["cs"], inst["cb"]):
        for nu in NU_GRID:
            V = ops - (q+mu)*Ei - nu*wq
            j = V.argmax(1)                              # (nT,N)
            F = FG[j]
            pr, E, cap = _evaluate(inst, k, lvl, T0g, F)
            obj = np.where(cap <= inst["W"]*(1+1e-9), pr - mu*E, -np.inf)
            i = int(np.argmax(obj))
            if np.isfinite(obj[i]) and (best is None or obj[i] > best[0]):
                best = (obj[i], T0g[i], F[i], q, nu, i)
    if best is None:
        return dict(feasible=False, profit=-np.inf, E=np.inf, obj=-np.inf, T0=np.nan, F=None, cap_use=np.inf)
    if refine and T0_grid is None:
        i = best[5]; lo = T0g[max(i-1,0)]; hi = T0g[min(i+1,len(T0g)-1)]
        sub = decode(inst, k, lvl, mu, T0_grid=np.linspace(lo, hi, 17), refine=False, F_grid=F_grid)
        if sub["feasible"] and sub["obj"] >= best[0]:
            return sub
    pr, E, cap = _evaluate(inst, k, lvl, np.array([best[1]]), best[2][None,:])
    return dict(feasible=True, profit=float(pr[0]), E=float(E[0]), obj=float(pr[0]-mu*E[0]),
                T0=float(best[1]), F=best[2], cap_use=float(cap[0]),
                G=float(inst["cost"][np.arange(3), lvl].sum()))

def budget_ok(inst, lvl):
    return inst["cost"][np.arange(3), lvl].sum() <= inst["Gmax"] + 1e-9
