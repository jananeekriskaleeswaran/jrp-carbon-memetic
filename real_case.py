"""Realistic 10-item case calibrated to public data (see table in the manuscript's case-study section).
Demand and prices: M5 (Walmart), store CA_1, department FOODS_3, ten best-selling items with <5% zero-sale days in
2014-15; D0 = 2015 annual units, p = 2015 mean selling price. Emission factors: UK DESNZ 2026 conversion factors.
Carbon prices: c_b = 0.045 $/kg (internal carbon price, in the range CDP reports), c_s = 0.012 $/kg (mean China
national ETS price, Dec 2025 - Sep 2026, ICAP). Everything not listed in OBS below is an assumption, stated here."""
import numpy as np, mi_model as M

OBS = dict(  # observed (M5)
    item=["FOODS_3_586","FOODS_3_252","FOODS_3_064","FOODS_3_714","FOODS_3_741","FOODS_3_555","FOODS_3_099",
          "FOODS_3_080","FOODS_3_744","FOODS_3_694"],
    D0=np.array([16361,14751,10115,9184,6986,6953,6831,6428,4491,4383],float),
    p=np.array([1.68,1.58,1.17,1.58,1.34,1.68,2.50,1.68,2.28,1.68]))
EF_REEFER_KM = 0.7263      # kg CO2e/km, HGV refrigerated diesel rigid 7.5-17 t, average laden (DESNZ 2026)
EF_REEFER_TKM = 0.51229    # kg CO2e/tonne.km, same vehicle (DESNZ 2026)
ASSUME = dict(lam=0.02, margin=0.28, h_frac=0.25, s_frac=0.30, trip_km=200.0, stop_km=20.0, unit_kg=0.5,
              inbound_km=300.0, eh=0.5, payoff=np.array([0.0, 0.02, 0.03, 0.045, 0.06]))

def real_instance(cb=0.045, cs=0.012, K_frac=0.8, cap_frac=0.7, budget_frac=0.6, seed=7, obs=None):
    obs = OBS if obs is None else obs
    rng = np.random.default_rng(seed); A = ASSUME
    D0, p = np.asarray(obs["D0"], float), np.asarray(obs["p"], float); N = len(D0); c = p*(1-A["margin"])
    it = dict(D0=D0, lam=np.full(N, A["lam"]), th=rng.uniform(0.1, 0.3, N), p=p, c=c, h=A["h_frac"]*c, s=A["s_frac"]*c,
              a=rng.uniform(5, 15, N), ea=np.full(N, A["stop_km"]*EF_REEFER_KM),
              ec=np.full(N, A["unit_kg"]/1000*A["inbound_km"]*EF_REEFER_TKM), eh=np.full(N, A["eh"]),
              w=np.ones(N))
    red = np.array([[0,.10,.20,.30,.40],[0,.10,.20,.30,.40],[0,.05,.10,.15,.20]])
    inst = dict(N=N, seed=seed, A0=100.0, eA0=A["trip_km"]*EF_REEFER_KM, cb=cb, cs=cs, red=red, cost=np.zeros_like(red),
                Gmax=np.inf, W=np.inf, K=0.0, **it)
    k1, l0 = np.ones(N, int), np.zeros(3, int)
    r = M.decode(inst, k1, l0, 0.0); Ej = M.source_emissions(inst, k1, l0, r["T0"], r["F"])
    inst["cost"] = A["payoff"][None, :]*red*Ej[:, None]          # level l pays for itself at carbon price payoff[l]
    inst["Gmax"] = budget_frac*inst["cost"][:, -1].sum(); inst["K"] = K_frac*r["E"]; inst["W"] = cap_frac*r["cap_use"]
    inst["E0"] = r["E"]; inst["profit0"] = r["profit"]
    return inst

# 100-item case: four California stores pooled as one distribution centre (M5 CA_1-CA_4, FOODS, <5% zero-sale days
# in 2014-15, top 100 by 2015 units); run with cap_frac=0.5 as in the paper's hard set.
OBS100 = dict(D0=np.array([59892, 56488, 47501, 33017, 30583, 30099, 26176, 22669, 19368, 18570, 16894, 16527, 16405, 15893, 15480, 15081, 14867, 14190, 13515, 13252, 12638, 12632, 12589, 12498, 12221, 12148, 12065, 11776, 11744, 11666, 11450, 11197, 10805, 10685, 10586, 10331, 10285, 10211, 9881, 9607, 9545, 9296, 9123, 9116, 8908, 8850, 8738, 8660, 8615, 8569, 8361, 8294, 8293, 8215, 8212, 8113, 8050, 8011, 7980, 7530, 7478, 7421, 7395, 6962, 6640, 6592, 6299, 6246, 6214, 6193, 5926, 5864, 5847, 5846, 5833, 5814, 5798, 5701, 5681, 5669, 5646, 5621, 5601, 5579, 5494, 5336, 5325, 5263, 5093, 5085, 5059, 5057, 5051, 5041, 5018, 4986, 4930, 4930, 4873, 4866],float), p=np.array([1.68, 4.98, 1.58, 2.48, 2.5, 1.58, 1.68, 2.5, 1.68, 2.3, 2.5, 0.98, 1.88, 1.68, 1.17, 3.36, 2.98, 2.01, 1.34, 1.68, 0.2, 2.28, 1.97, 2.3, 0.98, 1.68, 0.98, 0.98, 0.98, 3.0, 2.53, 5.53, 3.38, 1.96, 0.2, 1.96, 1.88, 5.53, 3.98, 0.2, 1.96, 2.3, 1.68, 0.2, 2.48, 1.68, 2.0, 3.98, 2.0, 2.48, 1.0, 1.72, 0.98, 2.0, 1.96, 3.37, 3.97, 0.2, 1.68, 0.98, 0.2, 1.78, 2.55, 0.2, 1.24, 1.67, 1.0, 1.0, 1.25, 1.68, 2.5, 1.0, 1.98, 2.48, 1.88, 4.15, 2.98, 2.0, 1.0, 5.96, 0.2, 1.98, 3.98, 5.53, 2.98, 0.98, 1.72, 1.48, 1.0, 3.19, 1.67, 3.98, 3.73, 1.28, 2.01, 4.88, 1.94, 5.96, 1.0, 2.98]))
