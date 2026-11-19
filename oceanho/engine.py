"""Vectorised 5G NR mobility engine (RRM measurement, L3 filtering, A3/CHO, RLM/RLF,
proactive ML handover, measurement relaxation, energy accounting)."""
import numpy as np
from .traces import DT, EPOCH
from .channel import two_ray_pl

# --------------------------- protocol / energy parameters ---------------------------
Q_OUT = -8.0          # dB, RLM out-of-sync SINR
T310 = 1.0            # s
T_REEST = 1.0         # s outage after RLF / HOF (re-establishment)
T_INT = 0.03          # s interruption of a successful HO
T_PP = 5.0            # s ping-pong window
L3_A = 0.5            # L3 filter coefficient (filterCoefficient k=4)
MEAS_STEPS = 2        # normal neighbour measurement period 0.4 s
RELAX_FACTOR = 8      # relaxed period 3.2 s
SIG_MEAS = 1.5        # dB L1 measurement error
E_CELL = 0.48e-3      # J per cell per measurement occasion
E_RLM = 0.10e-3       # J per serving-cell RLM sample
E_REPORT = 5e-3       # J per measurement report
E_HO = 40e-3          # J per HO execution (RACH + RRC)
E_REEST = 120e-3      # J per RLF/HOF re-establishment (search + RACH + RRC)
E_INFER = 0.05e-3     # J per on-buoy model inference
H1, TD, H2, W = 3, 20, 30, 16   # epochs: horizon, dwell, imminence window, history
# uplink sensor-report model (open-loop power control, UL-limited maritime coverage)
UL_EVERY, UL_BITS, UL_BW = 10, 32e3, 1.4e6     # every 10 s, 4 kB, 1.4 MHz allocation
UL_PMAX, UL_SNR_T, UL_ETA, UL_PC = 23.0, 3.0, 0.3, 0.1
UL_NI = -174 + 10 * np.log10(1.4e6) + 7 + 5   # noise + 5 dB interference margin (dBm)


def epoch_targets(rsrp_ls):
    """Epoch-level genie quantities from the large-scale RSRP (B, N, C)."""
    B, N, C = rsrp_ls.shape
    E = N // EPOCH
    ls1 = rsrp_ls[:, :E * EPOCH].reshape(B, E, EPOCH, C).mean(2)
    cs = np.concatenate([np.zeros((B, 1, C)), np.cumsum(ls1, 1)], 1)

    def fwd_mean(off, L):
        a = np.clip(np.arange(E) + off, 0, E)
        b = np.clip(np.arange(E) + off + L, 0, E)
        n = np.maximum(b - a, 1)[None, :, None]
        return (cs[:, b] - cs[:, a]) / n

    m_h = fwd_mean(H1, TD)          # future dwell mean used for target label
    m_0 = fwd_mean(0, TD)
    gap = m_0.max(2, keepdims=True) - m_0          # (B,E,C): best minus cell s
    need = gap > 1.0                                # HO needed if serving is s
    # forward sliding max over H2 epochs
    soon = np.zeros_like(need)
    acc = np.zeros_like(need)
    for k in range(H2):
        acc |= np.concatenate([need[:, k:], np.zeros_like(need[:, :k])], 1)
    soon = acc
    return m_h, soon, m_0


class Policy:
    """mode: 'a3' | 'cho' | 'pred' | 'kf'.  relax: 'none' | 'rel16' | 'pred' | 'random'."""

    def __init__(self, mode, hom=3.0, ttt=0.32, prep_off=0.0, relax="none",
                 predictor=None, lam_ho=0.5, lam_stay=1.01, t_relax=-1.0, name=None):
        self.mode, self.hom, self.ttt, self.prep_off = mode, hom, ttt, prep_off
        self.relax, self.predictor = relax, predictor
        self.lam_ho, self.lam_stay, self.t_relax = lam_ho, lam_stay, t_relax
        self.name = name or mode


def run(tr, dep, pol, seed=0, record=False, rec_every=2, keep_neg=1.0, sig_meas=SIG_MEAS, gnss_off=False):
    rng = np.random.default_rng(seed)
    rsrp = tr["rsrp"]
    B, N, C = rsrp.shape
    E = N // EPOCH
    bi = np.arange(B)
    lin = 10 ** (rsrp / 10.0)
    tot = lin.sum(2)
    noise = 10 ** (dep.noise_dbm / 10)
    m_h, soon_t, m_0 = epoch_targets(tr["rsrp_ls"])
    # sensor-derived epoch features
    hv = tr["heave"][:, :E * EPOCH].reshape(B, E, EPOCH)
    hstd = np.sqrt(np.maximum(_roll_mean(hv.mean(2) ** 2, 30) - _roll_mean(hv.mean(2), 30) ** 2, 0)
                   + hv.var(2))
    tl = tr["tilt"][:, :E * EPOCH].reshape(B, E, EPOCH).mean(2)
    trms = np.sqrt(_roll_mean(tl ** 2, 30))
    sig_h = np.clip(hstd, 0.02, 2.0)  # ~Hs/4 estimate from IMU
    # ---------------------------------- state ----------------------------------
    serv = rsrp[:, 0].argmax(1)
    L3 = rsrp[:, 0] + rng.normal(0, sig_meas, (B, C))
    a3t = np.zeros((B, C), int)
    prept = np.zeros((B, C), int)
    prepared = np.zeros((B, C), bool)
    rlft = np.zeros(B, int)
    out_until = np.zeros(B, int)
    last_from = np.full(B, -1)
    last_step = np.full(B, -10 ** 9)
    relaxed = np.zeros(B, bool)
    suppress = np.zeros(B, bool)
    ttt_steps = max(1, int(round(pol.ttt / DT)))
    cnt = {k: np.zeros(B) for k in ("ho", "pp", "hof", "rlf", "prep", "rep", "out", "e_meas",
                                     "e_sig", "e_inf", "e_ul", "se", "relax", "ml_ho", "abst", "stayacc", "nonbest", "lowsinr")}
    hist = dict(L3=np.zeros((B, W, C), np.float32), gnow=np.zeros((B, W, C), np.float32),
                gdel=np.zeros((B, W, C), np.float32), vr=np.zeros((B, W, C), np.float32),
                ld=np.zeros((B, W, C), np.float32), glob=np.zeros((B, W, 3), np.float32))
    servhist = np.zeros((B, 60))
    recs = []
    rand_relax = np.zeros(B, bool)

    def do_ho(mask, tgt, i, check_serv):
        j = min(i + 1, N - 1)
        s_now = serv[mask]
        t = tgt[mask]
        sinr_t = 10 * np.log10(lin[mask, j, t] / (dep.load * (tot[mask, j] - lin[mask, j, t]) + noise))
        sinr_s = 10 * np.log10(lin[mask, j, s_now] / (dep.load * (tot[mask, j] - lin[mask, j, s_now]) + noise))
        fail = sinr_t < Q_OUT
        if check_serv:
            fail |= sinr_s < Q_OUT
        idx = np.where(mask)[0]
        ok = idx[~fail]
        bad = idx[fail]
        # success
        pp = (t[~fail] == last_from[ok]) & ((i - last_step[ok]) * DT < T_PP)
        cnt["pp"][ok] += pp
        cnt["ho"][ok] += 1
        cnt["e_sig"][ok] += E_HO
        cnt["out"][ok] += T_INT
        last_from[ok] = serv[ok]
        last_step[ok] = i
        serv[ok] = t[~fail]
        # failure -> re-establishment on strongest cell
        cnt["hof"][bad] += 1
        cnt["e_sig"][bad] += E_REEST
        out_until[bad] = i + int(T_REEST / DT)
        serv[bad] = rsrp[bad, j].argmax(1)
        for arr in (a3t, prept):
            arr[idx] = 0
        prepared[idx] = False
        rlft[idx] = 0

    for i in range(N):
        e, sub = divmod(i, EPOCH)
        x = rsrp[:, i]
        # --------------------------- measurements / L3 ---------------------------
        period = np.where(relaxed, MEAS_STEPS * RELAX_FACTOR, MEAS_STEPS)
        meas = (i % period) == 0
        if meas.any():
            mb = np.where(meas)[0]
            L1 = x[mb] + rng.normal(0, sig_meas, (len(mb), C))
            L3[mb] = (1 - L3_A) * L3[mb] + L3_A * L1
            cnt["e_meas"][mb] += E_CELL * C
        # serving cell is always measured (RLM + RRM)
        L1s = x[bi, serv] + rng.normal(0, sig_meas, B)
        if i % MEAS_STEPS == 0:
            L3[bi, serv] = (1 - L3_A) * L3[bi, serv] + L3_A * L1s
        cnt["e_meas"] += E_RLM
        # ------------------------------- RLM / RLF -------------------------------
        sinr = 10 * np.log10(lin[bi, i, serv] / (dep.load * (tot[:, i] - lin[bi, i, serv]) + noise))
        conn = i >= out_until
        cnt["out"][~conn] += DT
        cnt["lowsinr"][conn & (sinr < -3.0)] += DT
        cnt["se"][conn] += np.minimum(np.log2(1 + 10 ** (sinr[conn] / 10)), 5.5) * DT
        rlft = np.where(conn & (sinr < Q_OUT), rlft + 1, 0)
        rl = rlft * DT >= T310
        if rl.any():
            cnt["rlf"][rl] += 1
            cnt["e_sig"][rl] += E_REEST
            out_until[rl] = i + int(T_REEST / DT)
            serv[rl] = x[rl].argmax(1)
            rlft[rl] = 0
            a3t[rl] = 0
            prepared[rl] = False
        conn = i >= out_until
        # ----------------------------- epoch processing ----------------------------
        if sub == 0 and e < E:
            pos = tr["pos"][:, i].astype(float)
            vel = tr["vel"][:, i].astype(float)
            if gnss_off:
                vel = np.zeros_like(vel)
            dvec = dep.xy[None] - pos[:, None]
            D = np.linalg.norm(dvec, axis=2)
            u = dvec / D[..., None]
            vr = (vel[:, None] * u).sum(2)
            gn = -two_ray_pl(D, dep.h[None], 1.0, dep.lam, sig_h[:, e][:, None])
            pf = pos + vel * H1
            Df = np.linalg.norm(dep.xy[None] - pf[:, None], axis=2)
            gf = -two_ray_pl(Df, dep.h[None], 1.0, dep.lam, sig_h[:, e][:, None])
            for k, v in (("L3", L3), ("gnow", gn), ("gdel", gf - gn), ("vr", vr), ("ld", np.log10(D / 1e3))):
                hist[k][:, :-1] = hist[k][:, 1:]
                hist[k][:, -1] = v
            hist["glob"][:, :-1] = hist["glob"][:, 1:]
            hist["glob"][:, -1] = np.stack([hstd[:, e], trms[:, e] / 10, np.linalg.norm(vel, axis=1)], 1)
            cnt["nonbest"] += conn & (m_0[:, e].max(1) - m_0[bi, e, serv] > 3.0)
            if e % UL_EVERY == 0:
                pl = (dep.p_re + dep.g_tx + dep.g_rx) - x[bi, serv]
                ptx = np.minimum(UL_PMAX, UL_SNR_T + UL_NI + pl)
                snr = ptx - pl - UL_NI
                se_ul = np.clip(np.log2(1 + 10 ** (snr / 10)), 0.05, 4.0)
                air = UL_BITS / (UL_BW * se_ul)
                cnt["e_ul"] += conn * (UL_PC + 10 ** (ptx / 10) / 1e3 / UL_ETA) * air
            servhist[:, :-1] = servhist[:, 1:]
            servhist[:, -1] = L3[bi, serv]
            nb = L3.copy()
            nb[bi, serv] = -np.inf
            order = np.argsort(-nb, 1)[:, :3]
            cand = np.concatenate([serv[:, None], order], 1)              # (B,4)
            ready = e >= W
            # ---- relaxation decision ----
            margin = L3[bi, cand[:, 1]] - L3[bi, serv]
            guard = (L3[bi, serv] > -105.0) & (margin < -3.0)
            if pol.relax == "rel16":
                rng_ = servhist.max(1) - servhist.min(1)
                relaxed = (rng_ < 3.0) & (e >= 60) & guard
            elif pol.relax == "edge":
                relaxed = guard.copy()
            elif pol.relax == "always":
                relaxed[:] = True
            elif pol.relax == "random":
                if e % 120 == 0:
                    rand_relax = rng.random(B) < 0.4
                relaxed = rand_relax & guard
            # ---- predictive handover ----
            suppress[:] = False
            if pol.mode in ("pred", "kf") or record:
                X = build_features(hist, cand, pol.predictor.ftype if pol.predictor else "full")
            if pol.mode == "pred" and ready:
                P, q = pol.predictor.proba(X)
                cnt["e_inf"] += E_INFER
                if pol.relax == "pred":
                    relaxed = (q < pol.t_relax) & guard
                k = P.argmax(1)
                pk = P.max(1)
                trig = conn & (k >= 1) & (pk >= pol.lam_ho)
                stay = conn & (k == 0) & (pk >= pol.lam_stay) & (L3[bi, serv] > -110.0) & (margin < 6.0)
                cnt["abst"] += conn & ~trig & ~stay
                cnt["stayacc"] += stay
                suppress = stay
                if trig.any():
                    tgt = cand[bi, np.where(k >= 1, k, 1)]
                    cnt["ml_ho"] += trig
                    cnt["prep"] += trig
                    cnt["e_sig"] += trig * E_REPORT
                    do_ho(trig, tgt, i, check_serv=False)
            if pol.mode == "kf" and ready:
                hL = hist["L3"]
                slope = (hL[:, -1] - hL[:, -6]) / 5.0
                pred = hL[:, -1] + slope * H1
                ps = pred[bi, serv]
                pn = pred.copy()
                pn[bi, serv] = -np.inf
                tg = pn.argmax(1)
                trig = conn & (pn[bi, tg] > ps + pol.hom) & (L3[bi, tg] > L3[bi, serv])
                if trig.any():
                    cnt["rep"] += trig
                    cnt["e_sig"] += trig * E_REPORT
                    do_ho(trig, tg, i, check_serv=True)
            cnt["relax"] += relaxed
            if record and ready and e % rec_every == 0:
                ylab = m_h[bi, e][bi[:, None], cand]           # (B,4)
                best = ylab.argmax(1)
                y = np.where(ylab[bi, best] - ylab[:, 0] > 1.0, best, 0)
                z = soon_t[bi, e, serv]
                keep = conn & ((y > 0) | z | (rng.random(B) < keep_neg))
                if keep.any():
                    recs.append((X[keep].copy(), y[keep], z[keep].astype(np.float32)))
        # ------------------------- reactive rules (A3 / CHO) -------------------------
        if pol.mode in ("a3", "cho", "pred"):
            ls = L3[bi, serv][:, None]
            hom = pol.hom
            cond = (L3 > ls + hom)
            cond[bi, serv] = False
            a3t = np.where(cond, a3t + 1, 0)
            active = conn & ~suppress
            if pol.mode == "a3":
                fire = active & (a3t.max(1) >= ttt_steps)
                if fire.any():
                    tg = np.where(a3t >= ttt_steps, L3, -np.inf).argmax(1)
                    cnt["rep"] += fire
                    cnt["e_sig"] += fire * E_REPORT
                    do_ho(fire, tg, i, check_serv=True)
            else:  # CHO (also fallback of the predictive policy)
                pc = (L3 > ls + pol.prep_off)
                pc[bi, serv] = False
                prept = np.where(pc, prept + 1, 0)
                newp = (prept >= 1) & ~prepared & conn[:, None]
                cnt["prep"] += newp.sum(1)
                cnt["rep"] += newp.any(1)
                cnt["e_sig"] += newp.any(1) * E_REPORT
                prepared |= newp
                prepared &= ~((L3 < ls + pol.prep_off - 3.0))
                ex = prepared & (a3t >= ttt_steps)
                fire = active & ex.any(1)
                if fire.any():
                    tg = np.where(ex, L3, -np.inf).argmax(1)
                    do_ho(fire, tg, i, check_serv=False)
    hours = N * DT / 3600.0
    res = {k: v / hours for k, v in cnt.items()}
    res["relax"] = cnt["relax"] / E
    res["se"] = cnt["se"] / (N * DT)
    res["out"] = cnt["out"] / hours                      # s per hour
    res["energy"] = (cnt["e_meas"] + cnt["e_sig"] + cnt["e_inf"] + cnt["e_ul"]) / hours  # J/h
    res["nonbest"] = cnt["nonbest"] / E
    res["lowsinr"] = cnt["lowsinr"] / hours
    res["moored"] = tr["moored"]
    res["U"] = tr["U"]
    if record:
        return res, recs
    return res


def _roll_mean(a, w):
    cs = np.cumsum(np.concatenate([np.zeros((a.shape[0], 1)), a], 1), 1)
    idx = np.arange(a.shape[1])
    lo = np.maximum(idx + 1 - w, 0)
    return (cs[:, idx + 1] - cs[:, lo]) / (idx + 1 - lo)


def build_features(hist, cand, ftype="full"):
    """(B, W, F) features over the candidate list [serving, n1, n2, n3]."""
    B = cand.shape[0]
    g = lambda a: np.take_along_axis(a, cand[:, None, :].repeat(W, 1), 2)  # (B,W,4)
    L = g(hist["L3"])
    rel = L - L[:, :, :1]
    rel[:, :, 0] = (L[:, :, 0] + 90.0) / 10.0
    slope = np.diff(L, axis=1, prepend=L[:, :1])
    slope[:, :, 1:] -= slope[:, :, :1]
    if ftype == "rsrp":
        return np.concatenate([rel / 5.0, slope], 2).astype(np.float32)
    gn = g(hist["gnow"])
    gd = g(hist["gdel"])
    geo_rel = (gn - gn[:, :, :1]) / 5.0
    geo_del = gd - gd[:, :, :1]
    geo_del[:, :, 0] = gd[:, :, 0]
    vr = g(hist["vr"])
    ld = g(hist["ld"])
    return np.concatenate([rel / 5.0, slope, geo_rel, geo_del, vr, ld, hist["glob"]], 2).astype(np.float32)
