
"""Solvers sharing one encoding, archive and evaluation budget:
NSGA-II, MOPSO and a selection hyper-heuristic (random, SW-UCB, tabular Q, DQN selectors).
Solution = (kidx[N] in 0..3 -> k in {1,2,4,8}, lvl[3] in 0..4, midx in 0..len(MUS)-1)."""
import numpy as np, time
import mi_model as M
KSET = np.array([1,2,4,8]); MUS = np.array([0,0.02,0.05,0.1,0.15,0.2,0.3,0.5,0.75,1.0,1.5,2.5])
NK, NL, NMU = 4, 5, len(MUS)

class Problem:
    def __init__(self, inst, budget, box=None):
        self.I, self.N, self.budget = inst, inst["N"], budget
        self.cache, self.evals, self.t0 = {}, 0, time.time()
        self.box = box
    def repair(self, s):
        kidx, lvl, m = s
        lvl = lvl.copy()
        while not M.budget_ok(self.I, lvl):
            c = self.I["cost"][np.arange(3), lvl]; j = int(np.argmax(c)); lvl[j] -= 1
        return (kidx, lvl, m)
    def evaluate(self, s):
        key = (s[0].tobytes(), s[1].tobytes(), int(s[2]))
        if key in self.cache: return self.cache[key]
        self.evals += 1
        r = M.decode(self.I, KSET[s[0]], s[1], MUS[s[2]])
        f = (-r["profit"], r["E"]) if r["feasible"] else (np.inf, np.inf)
        self.cache[key] = f
        return f
    def done(self): return self.evals >= self.budget
    def random_solution(self, rng):
        return self.repair((rng.integers(0,NK,self.N), rng.integers(0,NL,3), int(rng.integers(0,NMU))))

def dominates(a, b): return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])

def hv2d(F, ideal, nadir, ref=1.1):
    F = np.asarray([f for f in F if np.isfinite(f[0])])
    if len(F) == 0: return 0.0
    Z = (F - ideal)/(nadir - ideal)
    Z = Z[(Z[:,0] < ref) & (Z[:,1] < ref)]
    if len(Z) == 0: return 0.0
    Z = Z[np.argsort(Z[:,0])]; hv = 0.0; prev = ref
    for z0, z1 in Z:
        if z1 < prev: hv += (ref - z0)*(prev - z1); prev = z1
    return hv

class Archive:
    def __init__(self, cap=100): self.F, self.S, self.cap = [], [], cap
    def add(self, f, s):
        if not np.isfinite(f[0]): return False
        for g in self.F:
            if dominates(g, f) or (g[0] == f[0] and g[1] == f[1]): return False
        keep = [i for i, g in enumerate(self.F) if not dominates(f, g)]
        self.F = [self.F[i] for i in keep] + [f]; self.S = [self.S[i] for i in keep] + [s]
        if len(self.F) > self.cap: self._truncate()
        return True
    def _truncate(self):
        F = np.array(self.F); o = np.argsort(F[:,0]); Fs = F[o]
        contrib = np.full(len(F), np.inf)
        for j in range(1, len(F)-1):
            contrib[o[j]] = (Fs[j+1,0]-Fs[j,0])*(Fs[j-1,1]-Fs[j,1])
        i = int(np.argmin(contrib)); del self.F[i]; del self.S[i]

# ---------------- low-level heuristics ----------------
def _cp(s): return (s[0].copy(), s[1].copy(), int(s[2]))
def L1_k_up(s, P, rng):   s=_cp(s); i=rng.integers(P.N); s[0][i]=min(s[0][i]+1,NK-1); return s
def L2_k_down(s, P, rng): s=_cp(s); i=rng.integers(P.N); s[0][i]=max(s[0][i]-1,0); return s
def L3_k_swap(s, P, rng): s=_cp(s); i,j=rng.choice(P.N,2,replace=False) if P.N>1 else (0,0); s[0][[i,j]]=s[0][[j,i]]; return s
def L4_k_merge(s, P, rng):s=_cp(s); i,j=rng.integers(P.N,size=2); s[0][i]=s[0][j]; return s
def L5_grp_up(s, P, rng): s=_cp(s); g=rng.integers(NK); m=s[0]==g; s[0][m]=np.minimum(s[0][m]+1,NK-1); return s
def L6_grp_down(s,P,rng): s=_cp(s); g=rng.integers(NK); m=s[0]==g; s[0][m]=np.maximum(s[0][m]-1,0); return s
def L7_tech_up(s, P, rng):s=_cp(s); j=rng.integers(3); s[1][j]=min(s[1][j]+1,NL-1); return P.repair(s)
def L8_tech_dn(s, P, rng):s=_cp(s); j=rng.integers(3); s[1][j]=max(s[1][j]-1,0); return s
def L9_tech_mv(s, P, rng):
    s=_cp(s); a,b=rng.choice(3,2,replace=False); s[1][a]=min(s[1][a]+1,NL-1); s[1][b]=max(s[1][b]-1,0); return P.repair(s)
def L10_mu_up(s, P, rng): s=_cp(s); return (s[0], s[1], min(s[2]+int(rng.integers(1,3)), NMU-1))
def L11_mu_dn(s, P, rng): s=_cp(s); return (s[0], s[1], max(s[2]-int(rng.integers(1,3)), 0))
def L12_sample(s, P, rng, archive=None):
    """best of 5 random single-item k changes, judged by the same weighted objective"""
    best=None
    for _ in range(5):
        c=_cp(s); i=rng.integers(P.N); c[0][i]=rng.integers(NK); f=P.evaluate(c)
        sc = f[0] + MUS[c[2]]*f[1]
        if best is None or sc < best[0]: best=(sc,c)
        if P.done(): break
    return best[1]
LLHS = [L1_k_up,L2_k_down,L3_k_swap,L4_k_merge,L5_grp_up,L6_grp_down,L7_tech_up,L8_tech_dn,L9_tech_mv,L10_mu_up,L11_mu_dn,L12_sample]
GROUPS = {"cycle":[0,1,2,3,4,5], "tech":[6,7,8], "weight":[9,10], "sampling":[11]}

# ---------------- selectors ----------------
class RandomSel:
    def __init__(self, n, rng): self.n, self.rng = n, rng
    def choose(self, state): return int(self.rng.integers(self.n))
    def update(self, a, r, state, nstate): pass
class SWUCB:
    def __init__(self, n, rng, W=50, c=0.5): self.n, self.rng, self.W, self.c, self.hist = n, rng, W, c, []
    def choose(self, state):
        h = self.hist[-self.W:]; cnt = np.zeros(self.n); s = np.zeros(self.n)
        for a, r in h: cnt[a] += 1; s[a] += r
        if (cnt == 0).any(): return int(self.rng.choice(np.flatnonzero(cnt == 0)))
        return int(np.argmax(s/cnt + self.c*np.sqrt(2*np.log(len(h))/cnt)))
    def update(self, a, r, state, nstate): self.hist.append((a, r))
class TabQ:
    """state = (last LLH, improved?) ; epsilon-greedy"""
    def __init__(self, n, rng, alpha=0.2, gamma=0.8, eps=0.15):
        self.n, self.rng, self.al, self.g, self.eps = n, rng, alpha, gamma, eps; self.Q = np.zeros((n*2+1, n))
    def _s(self, st): return 0 if st["last"] < 0 else 1 + 2*st["last"] + int(st["imp"])
    def choose(self, st):
        if self.rng.random() < self.eps: return int(self.rng.integers(self.n))
        q = self.Q[self._s(st)]; return int(self.rng.choice(np.flatnonzero(q == q.max())))
    def update(self, a, r, st, nst):
        s, s2 = self._s(st), self._s(nst)
        self.Q[s, a] += self.al*(r + self.g*self.Q[s2].max() - self.Q[s, a])
class MLP:
    def __init__(self, nin, nh, nout, rng):
        self.W1 = rng.normal(0, 1/np.sqrt(nin), (nin, nh)); self.b1 = np.zeros(nh)
        self.W2 = rng.normal(0, 1/np.sqrt(nh), (nh, nout)); self.b2 = np.zeros(nout)
    def fwd(self, X):
        H = np.maximum(X@self.W1 + self.b1, 0); return H@self.W2 + self.b2, H
    def copy(self):
        m = MLP.__new__(MLP); m.W1, m.b1, m.W2, m.b2 = self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy(); return m
    def weights(self): return (self.W1, self.b1, self.W2, self.b2)
    def step(self, X, A, Y, lr=3e-3):
        out, H = self.fwd(X); d = np.zeros_like(out); idx = np.arange(len(A))
        d[idx, A] = (out[idx, A] - Y)/len(A); d = np.clip(d, -1, 1)
        gW2 = H.T@d; gb2 = d.sum(0); dH = (d@self.W2.T)*(H > 0); gW1 = X.T@dH; gb1 = dH.sum(0)
        if not hasattr(self, "m"): self.m = [np.zeros_like(p) for p in (self.W1,self.b1,self.W2,self.b2)]; self.v = [np.zeros_like(p) for p in self.m]; self.k = 0
        self.k += 1
        for i, (p, g) in enumerate(((self.W1,gW1),(self.b1,gb1),(self.W2,gW2),(self.b2,gb2))):
            self.m[i] = 0.9*self.m[i] + 0.1*g; self.v[i] = 0.999*self.v[i] + 0.001*g*g
            mh = self.m[i]/(1-0.9**self.k); vh = self.v[i]/(1-0.999**self.k); p -= lr*mh/(np.sqrt(vh)+1e-8)
class DQNSel:
    """DQN over problem/search-state features (progress, archive size, HV, current point, per-LLH history)."""
    def __init__(self, n, rng, net=None, train=False, eps=0.05, gamma=0.9):
        self.n, self.rng, self.train, self.eps, self.g = n, rng, train, eps, gamma
        self.net = net if net is not None else MLP(5 + 3*n, 32, n, rng); self.tgt = self.net.copy()
        self.buf, self.t = [], 0
    def choose(self, st):
        if self.rng.random() < self.eps: return int(self.rng.integers(self.n))
        return int(np.argmax(self.net.fwd(st["x"][None])[0][0]))
    def update(self, a, r, st, nst):
        if not self.train: return
        self.buf.append((st["x"], a, r, nst["x"])); self.buf = self.buf[-5000:]; self.t += 1
        if len(self.buf) >= 64 and self.t % 4 == 0:
            idx = self.rng.integers(len(self.buf), size=32)
            X = np.array([self.buf[i][0] for i in idx]); A = np.array([self.buf[i][1] for i in idx])
            R = np.array([self.buf[i][2] for i in idx]); X2 = np.array([self.buf[i][3] for i in idx])
            Y = R + self.g*self.tgt.fwd(X2)[0].max(1); self.net.step(X, A, Y)
        if self.t % 200 == 0: self.tgt = self.net.copy()

def initial_box(P, seed=0, n=60):
    """fixed per-instance normalisation box from a seeded random sample (same for every solver)"""
    rng = np.random.default_rng(10_000 + seed); F = []
    saved = P.evals
    for _ in range(n): F.append(P.evaluate(P.random_solution(rng)))
    P.evals = saved; P.cache = {}
    F = np.array([f for f in F if np.isfinite(f[0])])
    ideal = F.min(0); nadir = F.max(0); span = nadir - ideal
    return ideal - 0.3*span, nadir + 0.05*span

def hyper_heuristic(inst, budget, selector="dqn", seed=0, net=None, train=False, llh_mask=None, trace_every=100, eps=None, max_iter=None):
    rng = np.random.default_rng(seed); P = Problem(inst, budget); ideal, nadir = initial_box(P, inst["seed"])
    n = len(LLHS); allowed = np.arange(n) if llh_mask is None else np.array(llh_mask)
    sel = {"random": RandomSel(len(allowed), rng), "swucb": SWUCB(len(allowed), rng), "tabq": TabQ(len(allowed), rng),
           "dqn": DQNSel(len(allowed), rng, net=net, train=train, eps=(eps if eps is not None else (0.2 if train else 0.05)))}[selector]
    A = Archive(); succ = [[] for _ in allowed]; last_used = np.zeros(len(allowed)); last_r = np.zeros(len(allowed))
    for _ in range(10):
        s = P.random_solution(rng); A.add(P.evaluate(s), s)
    cur = A.S[rng.integers(len(A.S))]; hv = hv2d(A.F, ideal, nadir); trace = []; usage = np.zeros(len(allowed))
    def state(imp, last):
        fc = P.evaluate(cur); z = (np.array(fc) - ideal)/(nadir - ideal)
        x = np.concatenate([[P.evals/budget, len(A.F)/100, hv, np.clip(z[0], -1, 2), np.clip(z[1], -1, 2)],
                            [np.mean(h[-20:]) if h else 0 for h in succ], np.minimum((P.evals - last_used)/200, 1), last_r])
        return {"x": x, "imp": imp, "last": last}
    st = state(False, -1); it = 0
    while not P.done() and (max_iter is None or it < max_iter):
        a = sel.choose(st); usage[a] += 1
        s2 = LLHS[allowed[a]](cur, P, rng); f2 = P.evaluate(s2)
        entered = A.add(f2, s2); hv2 = hv2d(A.F, ideal, nadir)
        r = 100*(hv2 - hv) + (0.05 if entered else 0.0)
        succ[a].append(float(entered)); last_used[a] = P.evals; last_r[a] = r; hv = hv2
        if entered or rng.random() < 0.1: cur = s2 if entered else A.S[rng.integers(len(A.S))]
        nst = state(entered, a); sel.update(a, r, st, nst); st = nst; it += 1
        if it % trace_every == 0: trace.append((P.evals, time.time()-P.t0, hv))
    return dict(F=np.array(A.F), S=A.S, evals=P.evals, time=time.time()-P.t0, trace=trace, usage=usage, box=(ideal, nadir), net=getattr(sel, "net", None))

def nsga2(inst, budget, seed=0, pop=40, pm=None, trace_every=100):
    rng = np.random.default_rng(seed); P = Problem(inst, budget); ideal, nadir = initial_box(P, inst["seed"])
    N = P.N; pm = pm or 1.0/(N+4); A = Archive(); trace = []
    X = [P.random_solution(rng) for _ in range(pop)]; F = [P.evaluate(x) for x in X]
    for x, f in zip(X, F): A.add(f, x)
    def rank_crowd(F):
        F = np.array(F); n = len(F); fronts = []; dom = [set() for _ in range(n)]; cnt = np.zeros(n, int)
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
            for m in range(2):
                o = idx[np.argsort(Fz[idx, m])]; cd[o[0]] = cd[o[-1]] = np.inf
                span = Fz[o[-1], m] - Fz[o[0], m] or 1
                for q in range(1, len(o)-1): cd[o[q]] += (Fz[o[q+1], m] - Fz[o[q-1], m])/span
        return rank, cd
    rank, cd = rank_crowd(F); gen = 0
    while not P.done():
        kids = []
        while len(kids) < pop and not P.done():
            def tour():
                i, j = rng.integers(pop, size=2)
                return X[i] if (rank[i], -cd[i]) < (rank[j], -cd[j]) else X[j]
            a, b = tour(), tour()
            mk = rng.random(N) < 0.5; ml = rng.random(3) < 0.5
            c = (np.where(mk, a[0], b[0]), np.where(ml, a[1], b[1]), a[2] if rng.random() < 0.5 else b[2])
            k = c[0].copy(); l = c[1].copy(); m = c[2]
            mut = rng.random(N) < pm; k[mut] = rng.integers(0, NK, mut.sum())
            mut = rng.random(3) < pm*2; l[mut] = rng.integers(0, NL, mut.sum())
            if rng.random() < 0.2: m = int(np.clip(m + rng.integers(-2, 3), 0, NMU-1))
            c = P.repair((k, l, m)); kids.append(c)
        KF = [P.evaluate(c) for c in kids]
        for c, f in zip(kids, KF): A.add(f, c)
        X2 = X + kids; F2 = F + KF; rank2, cd2 = rank_crowd(F2)
        o = sorted(range(len(X2)), key=lambda i: (rank2[i], -cd2[i]))[:pop]
        X = [X2[i] for i in o]; F = [F2[i] for i in o]; rank, cd = rank_crowd(F); gen += 1
        trace.append((P.evals, time.time()-P.t0, hv2d(A.F, ideal, nadir)))
    return dict(F=np.array(A.F), S=A.S, evals=P.evals, time=time.time()-P.t0, trace=trace, box=(ideal, nadir))

def mopso(inst, budget, seed=0, swarm=40, w=0.5, c1=1.5, c2=1.5, trace_every=100):
    """random-key MOPSO: x in [0,1]^(N+4) decoded to (k, lvl, mu); leaders from the archive by crowding"""
    rng = np.random.default_rng(seed); P = Problem(inst, budget); ideal, nadir = initial_box(P, inst["seed"])
    N = P.N; D = N + 4; A = Archive(); trace = []
    def dec(x):
        x = np.clip(x, 0, 1-1e-9)
        return P.repair(((x[:N]*NK).astype(int), (x[N:N+3]*NL).astype(int), int(x[N+3]*NMU)))
    X = rng.random((swarm, D)); V = np.zeros((swarm, D)); pb = X.copy()
    pf = [P.evaluate(dec(x)) for x in X]
    for x, f in zip(X, pf): A.add(f, dec(x))
    while not P.done():
        F = np.array(A.F); o = np.argsort(F[:,0]); cdist = np.full(len(F), 1e9)
        for q in range(1, len(F)-1): cdist[o[q]] = (F[o[q+1],0]-F[o[q-1],0])/(abs(nadir[0]-ideal[0])) + (F[o[q-1],1]-F[o[q+1],1])/(abs(nadir[1]-ideal[1]))
        p = cdist/cdist.sum(); Ssnap = list(A.S)
        for i in range(swarm):
            if P.done(): break
            L = Ssnap[rng.choice(len(Ssnap), p=p)]
            lx = np.concatenate([(L[0]+rng.random(N))/NK, (L[1]+rng.random(3))/NL, [(L[2]+rng.random())/NMU]])
            V[i] = w*V[i] + c1*rng.random(D)*(pb[i]-X[i]) + c2*rng.random(D)*(lx-X[i])
            X[i] = np.clip(X[i] + V[i], 0, 1)
            if rng.random() < 0.1:
                j = rng.integers(D); X[i, j] = rng.random()
            s = dec(X[i]); f = P.evaluate(s); A.add(f, s)
            if dominates(f, pf[i]) or (not dominates(pf[i], f) and rng.random() < 0.5): pb[i] = X[i].copy(); pf[i] = f
        trace.append((P.evals, time.time()-P.t0, hv2d(A.F, ideal, nadir)))
    return dict(F=np.array(A.F), S=A.S, evals=P.evals, time=time.time()-P.t0, trace=trace, box=(ideal, nadir))
