"""Sensitivity of CR-PHO to the risk targets alpha_HO and delta_r (one seed, smaller fleets)."""
import json, os, time
import numpy as np
from oceanho.channel import Deployment
from oceanho.traces import make_set
from oceanho.engine import run, Policy
from oceanho.conformal import ltt_threshold, mondrian_lower
from run_experiments import collect, train_tan, TANPred, summarize, DELTA

dep = Deployment()
t0 = time.time()
seed = 7
tr = make_set(dep, 80, 5000 + seed)
X, y, z = collect(tr, dep, seed, keep_neg=0.2, rec_every=1)
del tr
mu, sd = X.reshape(-1, X.shape[2]).mean(0), X.reshape(-1, X.shape[2]).std(0) + 1e-6
pred = TANPred(train_tan((X - mu) / sd, y, z, True, "full", seed), mu, sd, "full")
ca = make_set(dep, 40, 6000 + seed)
Xc, yc, zc = collect(ca, dep, seed + 1, keep_neg=1.0, rec_every=4)
del ca
pred.net.fit_temperature(pred.prep(Xc), yc)
P, q = pred.proba(Xc)
k, pk = P.argmax(1), P.max(1)
m0 = k == 0
lam_st, _ = ltt_threshold(pk[m0], (k[m0] != yc[m0]).astype(int), 0.02, DELTA / 2,
                          grid=np.round(np.arange(0.999, 0.499, -0.001), 3))
te = make_set(dep, 40, 7000 + seed)
print(f"prepared in {time.time()-t0:.0f}s", flush=True)
out = {"alpha": {}, "delta_r": {}}
m = k >= 1
for a in (0.05, 0.10, 0.20, 0.30, 0.40):
    lam, _ = ltt_threshold(pk[m], (k[m] != yc[m]).astype(int), a, DELTA / 2)
    tr_ = mondrian_lower(q[zc > 0], 0.05)
    r = summarize(run(te, dep, Policy("pred", 4.0, 0.64, predictor=pred, lam_ho=lam, lam_stay=lam_st,
                                      relax="pred", t_relax=tr_), seed=3))
    out["alpha"][a] = dict(lam=float(lam), **{kk: r[kk] for kk in ("ho", "pp_ratio", "fail", "out", "energy", "ml_ho")})
    print("alpha", a, out["alpha"][a], flush=True)
for d in (0.01, 0.02, 0.05, 0.10, 0.20):
    tr_ = mondrian_lower(q[zc > 0], d)
    r = summarize(run(te, dep, Policy("pred", 4.0, 0.64, predictor=pred, lam_ho=1.01, lam_stay=lam_st,
                                      relax="pred", t_relax=tr_), seed=3))
    out["delta_r"][d] = dict(tau=float(tr_), **{kk: r[kk] for kk in ("ho", "fail", "out", "energy", "relax")})
    print("delta_r", d, out["delta_r"][d], flush=True)
json.dump(out, open("results/sensitivity_offline_alphaHO.json", "w"), indent=1)
print(f"done {time.time()-t0:.0f}s")
