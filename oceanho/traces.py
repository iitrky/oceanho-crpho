"""Buoy trace generation: drift kinematics + wave motion + per-cell RSRP time series."""
import numpy as np
from .channel import two_ray_pl, ShadowField, pm_waves, crest_heights, knife_edge_db

DT = 0.2          # simulation step (s)
EPOCH = 5         # steps per decision epoch (1 s)


def drift_velocity(n, rng, U, tide_amp, wind_dir, tau_ou=300.0, sig_ou=0.08):
    """Tidal + wind-driven (3 % rule) + Stokes + Ornstein-Uhlenbeck drift (m/s)."""
    t = np.arange(n) * DT
    T_m2 = 44712.0
    phase = rng.uniform(0, 2 * np.pi)
    tide_dir = rng.normal(0.0, 0.25)                    # mostly along-shore
    tide = tide_amp * np.cos(2 * np.pi * t / T_m2 + phase)
    vx = tide * np.cos(tide_dir)
    vy = tide * np.sin(tide_dir) * 0.6
    vx += 0.03 * U * np.cos(wind_dir) + 0.01 * U * np.cos(wind_dir)
    vy += 0.03 * U * np.sin(wind_dir) + 0.01 * U * np.sin(wind_dir)
    a = np.exp(-DT / tau_ou)
    s = sig_ou * np.sqrt(1 - a ** 2)
    ou = np.zeros((n, 2))
    e = rng.normal(0, s, size=(n, 2))
    for i in range(1, n):
        ou[i] = a * ou[i - 1] + e[i]
    return np.stack([vx, vy], 1) + ou


def make_buoy(dep, rng, shadow, T=7200.0, U=None, tide_amp=None, moored=None,
              gnss_noise=2.0, imu_noise=0.05, storm=None):
    n = int(T / DT)
    t = np.arange(n) * DT
    if U is None:
        U = rng.uniform(3.0, 13.0)
    if tide_amp is None:
        tide_amp = rng.uniform(0.5, 2.0)
    if moored is None:
        moored = rng.random() < 0.3
    x0, x1, y0, y1 = dep.region
    wind_dir = rng.uniform(0, 2 * np.pi)
    v = drift_velocity(n, rng, U, tide_amp, wind_dir)
    if moored:
        # anchor near a cell border: accept points where top-2 mean RSRP gap < 3 dB
        for _ in range(200):
            p = np.array([rng.uniform(x0 + 1e3, x1 - 1e3), rng.uniform(y0 + 500, y1 - 1e3)])
            D = np.linalg.norm(dep.xy - p, axis=1)
            r = -two_ray_pl(D, dep.h, 1.0, dep.lam, 0.25)
            srt = np.sort(r)
            if srt[-1] - srt[-2] < 3.0:
                break
        R = rng.uniform(40, 150)
        sp = np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
        pos = p + R * (v / sp) * np.tanh(sp / 0.3)
        vel = np.gradient(pos, DT, axis=0)
    else:
        p = np.array([rng.uniform(x0 + 500, x1 - 500), rng.uniform(y0 + 300, y1 - 300)])
        pos = np.zeros((n, 2))
        pos[0] = p
        vel = v.copy()
        for i in range(1, n):
            q = pos[i - 1] + vel[i - 1] * DT
            for d, lo, hi in ((0, x0, x1), (1, y0, y1)):
                if q[d] < lo or q[d] > hi:
                    vel[i:, d] *= -1
                    q[d] = np.clip(q[d], lo, hi)
            pos[i] = q
    if storm is None:
        eta, tx, ty, hs, comp = pm_waves(U, t, rng)
        w_st = None
        sigma_h = hs / 4.0
    else:
        # non-stationary sea: linear cross-fade from wind speed storm[0] to storm[1] over the trace
        U = storm[1]
        wd = rng.uniform(0, 2 * np.pi)
        e0, x0, y0_, h0, c0 = pm_waves(storm[0], t, rng, mean_dir=wd)
        e1, x1, y1_, h1, c1 = pm_waves(storm[1], t, rng, mean_dir=wd)
        w_st = (t / t[-1])
        eta = (1 - w_st) * e0 + w_st * e1
        tx = (1 - w_st) * x0 + w_st * x1
        ty = (1 - w_st) * y0_ + w_st * y1_
        hs = float(np.mean((1 - w_st) * h0 + w_st * h1))
        sigma_h = (((1 - w_st) * h0 + w_st * h1) / 4.0)[:, None]
    hr = np.clip(1.0 + eta, 0.2, None)
    dvec = dep.xy[None, :, :] - pos[:, None, :]          # (n, C, 2)
    D = np.linalg.norm(dvec, axis=2)
    az = np.arctan2(dvec[..., 1], dvec[..., 0])
    pl_inst = two_ray_pl(D, dep.h[None, :], hr[:, None], dep.lam, sigma_h)
    pl_mean = two_ray_pl(D, dep.h[None, :], 1.0, dep.lam, sigma_h)
    th = tx[:, None] * np.cos(az) + ty[:, None] * np.sin(az)
    g_tilt = np.maximum(-12.0 * (th / 30.0) ** 2, -20.0)
    # wave-crest blockage toward each gNB (azimuth of the mean position)
    az0 = np.arctan2(dvec[:, :, 1].mean(0), dvec[:, :, 0].mean(0))
    if w_st is None:
        crest, d_obs = crest_heights(t, comp, az0)
    else:
        ca, da = crest_heights(t, c0, az0)
        cb, db = crest_heights(t, c1, az0)
        crest = (1 - w_st[:, None]) * ca + w_st[:, None] * cb
        d_obs = (1 - w_st[:, None]) * da + w_st[:, None] * db
    h_los = hr[:, None] + (dep.h[None, :] - hr[:, None]) * d_obs / D
    l_blk = knife_edge_db(crest - h_los, d_obs, dep.lam)
    sh = shadow(pos[:, 0], pos[:, 1])
    base = dep.p_re + dep.g_tx + dep.g_rx + sh
    rsrp = (base - pl_inst + g_tilt - l_blk).astype(np.float32)      # instantaneous
    rsrp_ls = (base - pl_mean).astype(np.float32)            # large-scale (genie)
    # sensor observations available on the buoy
    pos_obs = pos + rng.normal(0, gnss_noise, size=pos.shape)
    vel_obs = vel + rng.normal(0, 0.05, size=vel.shape)
    acc = eta + rng.normal(0, imu_noise, size=n)             # heave from IMU integration
    tilt_obs = np.hypot(tx, ty) + rng.normal(0, 0.5, size=n)
    return dict(rsrp=rsrp, rsrp_ls=rsrp_ls, pos=pos_obs.astype(np.float32),
                vel=vel_obs.astype(np.float32), heave=acc.astype(np.float32),
                tilt=tilt_obs.astype(np.float32), U=U, hs=hs, moored=moored,
                tide=tide_amp, sigma_h=float(np.mean(sigma_h)))


def make_set(dep, n_buoys, seed, T=7200.0, **kw):
    rng = np.random.default_rng(seed)
    shadow = ShadowField(dep, rng)
    bs = [make_buoy(dep, rng, shadow, T=T, **kw) for _ in range(n_buoys)]
    out = {k: np.stack([b[k] for b in bs]) for k in ("rsrp", "rsrp_ls", "pos", "vel", "heave", "tilt")}
    for k in ("U", "hs", "moored", "tide", "sigma_h"):
        out[k] = np.array([b[k] for b in bs])
    return out
