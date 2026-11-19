"""End-to-end experiment pipeline for the OceanHO sandbox.

python run_experiments.py --seeds 0 1 2 --out results
"""
import argparse, json, time, os, pickle
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from oceanho.channel import Deployment
from oceanho.traces import make_set
from oceanho.engine import run, Policy
from oceanho.model import TemporalAttentionNet
from oceanho.conformal import ltt_threshold, mondrian_lower, ece, reliability

N_TR, N_CAL, N_TE, T_H = (120, 40, 60, 7200.0) if not os.environ.get("QUICK") else (16, 8, 8, 1800.0)
ALPHA_HO, ALPHA_STAY, DELTA, DELTA_R = 0.10, 0.02, 0.05, 0.05
NF_RSRP = 8


class TANPred:
    def __init__(self, net, mu, sd, ftype="full"):
        self.net, self.mu, self.sd, self.ftype = net, mu, sd, "full"
        self.sl = slice(0, NF_RSRP) if ftype == "rsrp" else slice(None)

    def prep(self, X):
        return ((X - self.mu) / self.sd)[:, :, self.sl]

    def proba(self, X):
        P, q, _ = self.net.predict(self.prep(X))
        return P, q


class SKPred:
    def __init__(self, model, mu, sd, ftype, last_w):
        self.m, self.mu, self.sd, self.ftype, self.lw = model, mu, sd, "full", last_w
        self.sl = slice(0, NF_RSRP) if ftype == "rsrp" else slice(None)

    def prep(self, X):
        Z = ((X - self.mu) / self.sd)[:, -self.lw:, self.sl]
        return Z.reshape(len(Z), -1)

    def proba(self, X):
        p = self.m.predict_proba(self.prep(X))
        P = np.zeros((len(X), 4))
        P[:, self.m.classes_] = p
        return P, np.zeros(len(X))


def collect(tr, dep, seed, keep_neg, rec_every):
    _, recs = run(tr, dep, Policy("a3", 3.0, 0.32, relax="random"), seed=seed, record=True,
                  rec_every=rec_every, keep_neg=keep_neg)
    X = np.concatenate([r[0] for r in recs])
    y = np.concatenate([r[1] for r in recs])
    z = np.concatenate([r[2] for r in recs])
    return X, y, z


def summarize(res):
    keys = ["ho", "pp", "hof", "rlf", "out", "se", "energy", "e_meas", "e_sig", "e_ul", "relax", "prep", "ml_ho", "stayacc", "abst", "nonbest", "lowsinr"]
    out = {k: float(np.mean(res[k])) for k in keys}
    out["pp_ratio"] = float(np.sum(res["pp"]) / max(np.sum(res["ho"]), 1e-9))
    out["fail"] = out["hof"] + out["rlf"]
    m = res["moored"].astype(bool)
    out["ho_moored"] = float(np.mean(res["ho"][m])) if m.any() else np.nan
    out["ho_drift"] = float(np.mean(res["ho"][~m]))
    for nm, lo, hi in (("calm", 0, 6), ("moderate", 6, 10), ("rough", 10, 99)):
        b = (res["U"] >= lo) & (res["U"] < hi)
        if b.any():
            out[nm] = {k: float(np.mean(res[k][b])) for k in ("ho", "pp", "hof", "rlf", "out", "se", "energy", "lowsinr")}
    return out


def pred_metrics(pred, X, y, z, lam_ho, lam_stay, t_relax):
    P, q = pred.proba(X)
    k, pk = P.argmax(1), P.max(1)
    acc_ho = (k >= 1) & (pk >= lam_ho)
    acc_st = (k == 0) & (pk >= lam_stay)
    pos = y >= 1
    f1 = []
    for c in range(4):
        tp = ((k == c) & (y == c)).sum()
        fp = ((k == c) & (y != c)).sum()
        fn = ((k != c) & (y == c)).sum()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return dict(acc=float((k == y).mean()), macro_f1=float(np.mean(f1)), ece=float(ece(P, y)),
                acc_pos=float((k[pos] == y[pos]).mean()) if pos.any() else np.nan,
                cov_ho=float(acc_ho.sum() / max(pos.sum(), 1)),
                risk_ho=float((k[acc_ho] != y[acc_ho]).mean()) if acc_ho.any() else np.nan,
                cov_stay=float(acc_st.mean()),
                risk_stay=float((k[acc_st] != y[acc_st]).mean()) if acc_st.any() else np.nan,
                relax_rate=float((q < t_relax).mean()),
                relax_miss=float((q[z > 0] < t_relax).mean()) if (z > 0).any() else np.nan)


def train_tan(Xn, y, z, attention, ftype, seed, epochs=12):
    Xs = Xn[:, :, :NF_RSRP] if ftype == "rsrp" else Xn
    net = TemporalAttentionNet(F=Xs.shape[2], W=Xs.shape[1], d=32, attention=attention, seed=seed)
    net.fit(Xs, y, z, epochs=epochs, bs=512, lr=2e-3, seed=seed)
    return net


def calibrate(pred, Xc, yc, zc, use_ts=True):
    if use_ts and isinstance(pred, TANPred):
        pred.net.fit_temperature(pred.prep(Xc), yc)
    P, q = pred.proba(Xc)
    k, pk = P.argmax(1), P.max(1)
    m = k >= 1
    lam_ho, tr_ho = ltt_threshold(pk[m], (k[m] != yc[m]).astype(int), ALPHA_HO, DELTA / 2)
    m0 = k == 0
    lam_st, tr_st = ltt_threshold(pk[m0], (k[m0] != yc[m0]).astype(int), ALPHA_STAY, DELTA / 2,
                                  grid=np.round(np.arange(0.999, 0.499, -0.001), 3))
    t_relax = mondrian_lower(q[zc > 0], DELTA_R)
    return lam_ho, lam_st, t_relax, tr_ho, tr_st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dep = Deployment()
    allres = {}
    for seed in a.seeds:
        t0 = time.time()
        R = {}
        tr = make_set(dep, N_TR, 1000 + seed, T=T_H)
        X, y, z = collect(tr, dep, seed, keep_neg=0.2, rec_every=1)
        del tr
        mu = X.reshape(-1, X.shape[2]).mean(0)
        sd = X.reshape(-1, X.shape[2]).std(0) + 1e-6
        Xn = (X - mu) / sd
        print(f"[seed {seed}] train samples {len(y)} classes {np.bincount(y)} soon {z.mean():.3f} ({time.time()-t0:.0f}s)", flush=True)
        ca = make_set(dep, N_CAL, 2000 + seed, T=T_H)
        Xc, yc, zc = collect(ca, dep, seed + 7, keep_neg=1.0, rec_every=4)
        del ca
        te = make_set(dep, N_TE, 3000 + seed, T=T_H)
        Xt, yt, zt = collect(te, dep, seed + 9, keep_neg=1.0, rec_every=4)
        print(f"[seed {seed}] calib {len(yc)} test {len(yt)} ({time.time()-t0:.0f}s)", flush=True)
        # ------------------------------ models ------------------------------
        preds = {}
        preds["prop"] = TANPred(train_tan(Xn, y, z, True, "full", seed), mu, sd, "full")
        preds["noatt"] = TANPred(train_tan(Xn, y, z, False, "full", seed), mu, sd, "full")
        preds["nophys"] = TANPred(train_tan(Xn, y, z, True, "rsrp", seed), mu, sd, "rsrp")
        print(f"[seed {seed}] TAN trained ({time.time()-t0:.0f}s)", flush=True)
        r = np.random.default_rng(seed)
        sub = r.choice(len(y), size=min(len(y), 80000), replace=False)
        mlp = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=60, early_stopping=True, random_state=seed)
        mlp.fit(Xn[sub][:, :, :NF_RSRP].reshape(len(sub), -1), y[sub])
        preds["dnn"] = SKPred(mlp, mu, sd, "rsrp", 16)
        hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
        hgb.fit(Xn[sub][:, -8:].reshape(len(sub), -1), y[sub])
        preds["hgb"] = SKPred(hgb, mu, sd, "full", 8)
        print(f"[seed {seed}] baselines trained ({time.time()-t0:.0f}s)", flush=True)
        # raw (uncalibrated) metrics of proposed, then calibration
        P_raw, _ = preds["prop"].proba(Xt)
        R["ece_raw"] = float(ece(P_raw, yt))
        R["rel_raw"] = reliability(P_raw, yt).tolist()
        cal = {}
        for k_ in ("prop", "noatt", "nophys"):
            cal[k_] = calibrate(preds[k_], Xc, yc, zc)
        P_ts, q_ts = preds["prop"].proba(Xt)
        R["rel_ts"] = reliability(P_ts, yt).tolist()
        R["T"] = float(preds["prop"].net.T)
        R["ltt_ho_trace"] = [list(map(float, t)) for t in cal["prop"][3]]
        R["thr"] = {k_: [float(v) for v in cal[k_][:3]] for k_ in cal}
        # risk-coverage curve (test) for proposed
        k_t, pk_t = P_ts.argmax(1), P_ts.max(1)
        rc = []
        for lam in np.arange(0.30, 1.0, 0.02):
            m = (k_t >= 1) & (pk_t >= lam)
            rc.append((float(lam), float(m.sum() / max((yt >= 1).sum(), 1)),
                       float((k_t[m] != yt[m]).mean()) if m.sum() > 20 else np.nan))
        R["risk_cov"] = rc
        # attention profile
        _, _, A = preds["prop"].net.predict(preds["prop"].prep(Xt[yt >= 1][:5000]))
        R["att_pos"] = A.mean(0).tolist()
        _, _, A0 = preds["prop"].net.predict(preds["prop"].prep(Xt[yt == 0][:5000]))
        R["att_neg"] = A0.mean(0).tolist()
        R["pred"] = {}
        for k_ in ("prop", "noatt", "nophys"):
            lh, ls_, trx = cal[k_][:3]
            R["pred"][k_] = pred_metrics(preds[k_], Xt, yt, zt, lh, ls_, trx)
        for k_ in ("dnn", "hgb"):
            R["pred"][k_] = pred_metrics(preds[k_], Xt, yt, zt, 0.5, 1.01, -1)
        print(f"[seed {seed}] pred metrics {json.dumps(R['pred']['prop'])}", flush=True)
        # ------------------------------ policies ------------------------------
        lh, ls_, trx = cal["prop"][:3]
        pols = {
            "A3-Std": Policy("a3", 3.0, 0.32),
            "A3-Robust": Policy("a3", 5.0, 1.28),
            "A3-Rel16": Policy("a3", 3.0, 0.32, relax="rel16"),
            "A3-Robust-Edge": Policy("a3", 5.0, 1.28, relax="edge"),
            "CHO": Policy("cho", 3.0, 0.32, prep_off=0.0),
            "KF-PHO": Policy("kf", 3.0),
            "DNN-PHO": Policy("pred", 4.0, 0.64, predictor=preds["dnn"], lam_ho=0.5),
            "HGB-PHO": Policy("pred", 4.0, 0.64, predictor=preds["hgb"], lam_ho=0.5),
            "Proposed": Policy("pred", 4.0, 0.64, predictor=preds["prop"], lam_ho=lh, lam_stay=ls_,
                               relax="pred", t_relax=trx),
            # ablations
            "w/o attention": Policy("pred", 4.0, 0.64, predictor=preds["noatt"], lam_ho=cal["noatt"][0],
                                    lam_stay=cal["noatt"][1], relax="pred", t_relax=cal["noatt"][2]),
            "w/o physics": Policy("pred", 4.0, 0.64, predictor=preds["nophys"], lam_ho=cal["nophys"][0],
                                  lam_stay=cal["nophys"][1], relax="pred", t_relax=cal["nophys"][2]),
            "w/o risk control": Policy("pred", 4.0, 0.64, predictor=preds["prop"], lam_ho=0.5, lam_stay=0.5,
                                       relax="pred", t_relax=float(np.quantile(q_ts, 0.5))),
            "w/o stay gate": Policy("pred", 4.0, 0.64, predictor=preds["prop"], lam_ho=lh, lam_stay=1.01,
                                    relax="pred", t_relax=trx),
            "w/o relaxation": Policy("pred", 4.0, 0.64, predictor=preds["prop"], lam_ho=lh, lam_stay=ls_),
        }
        R["policy"] = {}
        for name, p in pols.items():
            R["policy"][name] = summarize(run(te, dep, p, seed=seed + 11))
            print(f"[seed {seed}] {name:18s} {json.dumps({k: (round(v, 3) if not isinstance(v, dict) else None) for k, v in R['policy'][name].items()})}", flush=True)
        # ------------------------------ robustness ------------------------------
        R["robust"] = {}
        for name in ("A3-Std", "A3-Robust-Edge", "CHO", "HGB-PHO", "Proposed"):
            R["robust"][name + "|noise3dB"] = summarize(run(te, dep, pols[name], seed=seed + 13, sig_meas=3.0))
            R["robust"][name + "|gnss_off"] = summarize(run(te, dep, pols[name], seed=seed + 13, gnss_off=True))
        del te
        # ------------------------------ OOD ------------------------------
        R["ood"] = {}
        oods = {"very_rough": dict(dep=dep, kw=dict(U=15.0)),
                "fast_tide": dict(dep=dep, kw=dict(tide_amp=2.6)),
                "new_layout": dict(dep=Deployment("shifted"), kw={})}
        for on, spec in oods.items():
            ot = make_set(spec["dep"], 30 if not os.environ.get("QUICK") else 6, 4000 + seed, T=T_H, **spec["kw"])
            Xo, yo, zo = collect(ot, spec["dep"], seed + 17, keep_neg=1.0, rec_every=4)
            R["ood"][on] = {"pred": pred_metrics(preds["prop"], Xo, yo, zo, lh, ls_, trx)}
            for name in ("A3-Std", "A3-Robust-Edge", "CHO", "HGB-PHO", "Proposed"):
                R["ood"][on][name] = summarize(run(ot, spec["dep"], pols[name], seed=seed + 19))
            print(f"[seed {seed}] OOD {on}: {json.dumps(R['ood'][on]['pred'])}", flush=True)
            del ot
        R["time_s"] = time.time() - t0
        allres[seed] = R
        with open(f"{a.out}/results.json", "w") as f:
            json.dump(allres, f, indent=1)
        print(f"[seed {seed}] done in {R['time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
