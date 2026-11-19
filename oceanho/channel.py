"""Maritime 5G NR channel and buoy-motion models for the OceanHO sandbox.

Components
----------
* Coastal deployment: shore gNBs and offshore-platform gNBs.
* Pierson-Moskowitz wave synthesis -> buoy heave and 2-axis tilt.
* Rough-sea two-ray path loss with instantaneous antenna height.
* Elevation-pattern loss of a tilted collinear antenna, projected per gNB azimuth.
* Spatially correlated log-normal shadowing (Gudmundson-type, grid interpolation).
"""
import numpy as np

G = 9.81
C_LIGHT = 3e8


class Deployment:
    def __init__(self, layout="default", fc=3.5e9, p_re_dbm=18.0, g_tx=15.0, g_rx=5.0,
                 nf_db=7.0, scs=30e3, load=0.7):
        if layout == "default":
            shore = [(1.0, 0.0), (5.5, 0.0), (10.0, 0.0), (14.5, 0.0), (19.0, 0.0)]
            off = [(3.0, 4.0), (8.0, 4.5), (13.0, 4.0), (18.0, 4.5),
                   (5.5, 8.5), (10.5, 9.0), (15.5, 8.5)]
        elif layout == "shifted":  # OOD layout: platforms moved, one extra shore site
            shore = [(2.5, 0.0), (7.5, 0.0), (12.5, 0.0), (17.5, 0.0)]
            off = [(1.5, 5.5), (6.0, 3.5), (11.0, 6.0), (16.0, 3.0), (19.0, 7.5),
                   (4.0, 10.0), (9.0, 9.5), (14.0, 10.5)]
        else:
            raise ValueError(layout)
        self.xy = np.array(shore + off, dtype=float) * 1e3  # metres
        self.h = np.array([30.0] * len(shore) + [25.0] * len(off))
        self.C = len(self.xy)
        self.fc = fc
        self.lam = C_LIGHT / fc
        self.p_re = p_re_dbm
        self.g_tx = g_tx
        self.g_rx = g_rx
        self.noise_dbm = -174 + 10 * np.log10(scs) + nf_db
        self.load = load
        self.region = (0.0, 20e3, 300.0, 12e3)  # xmin xmax ymin ymax


def two_ray_pl(D, ht, hr, lam, sigma_h):
    """Rough-surface two-ray path loss (dB). D: ground distance (m)."""
    D = np.maximum(D, 10.0)
    d_los = np.sqrt(D ** 2 + (ht - hr) ** 2)
    fspl = 20 * np.log10(4 * np.pi * d_los / lam)
    dphi = 4 * np.pi * ht * hr / (lam * D)
    sinpsi = (ht + hr) / D
    rho = np.exp(-2.0 * (2 * np.pi * sigma_h * sinpsi / lam) ** 2)
    gamma = -1.0
    field = np.abs(1.0 + rho * gamma * np.exp(-1j * dphi))
    field = np.maximum(field, 1e-3)
    return fspl - 20 * np.log10(field)


class ShadowField:
    """Spatially correlated shadowing per gNB on a coarse grid (bilinear interp)."""

    def __init__(self, dep, rng, sigma=3.0, dcorr=150.0):
        x0, x1, y0, y1 = dep.region
        self.dx = dcorr
        self.nx = int((x1 - x0) / dcorr) + 3
        self.ny = int((y1 + 500 - 0) / dcorr) + 3
        self.x0, self.y0 = x0 - dcorr, -dcorr
        self.grid = rng.normal(0, sigma, size=(dep.C, self.nx, self.ny))

    def __call__(self, x, y):
        gx = (x - self.x0) / self.dx
        gy = (y - self.y0) / self.dx
        i = np.clip(np.floor(gx).astype(int), 0, self.nx - 2)
        j = np.clip(np.floor(gy).astype(int), 0, self.ny - 2)
        fx = np.clip(gx - i, 0, 1)
        fy = np.clip(gy - j, 0, 1)
        g = self.grid
        v = (g[:, i, j] * (1 - fx) * (1 - fy) + g[:, i + 1, j] * fx * (1 - fy)
             + g[:, i, j + 1] * (1 - fx) * fy + g[:, i + 1, j + 1] * fx * fy)
        return v.T  # (T, C)


def pm_waves(U, t, rng, n_comp=24, spread=0.6, mean_dir=None):
    """Pierson-Moskowitz sea: returns heave eta(t), tilt components (deg), Hs."""
    wp = 0.877 * G / U
    w = np.linspace(0.6 * wp, 3.0 * wp, n_comp)
    dw = w[1] - w[0]
    alpha, beta = 8.1e-3, 0.74
    w0 = G / U
    S = alpha * G ** 2 / w ** 5 * np.exp(-beta * (w0 / w) ** 4)
    a = np.sqrt(2 * S * dw)
    k = w ** 2 / G
    ph = rng.uniform(0, 2 * np.pi, n_comp)
    if mean_dir is None:
        mean_dir = rng.uniform(0, 2 * np.pi)
    dirs = mean_dir + rng.normal(0, spread, n_comp)
    arg = np.outer(t, w) + ph  # (T, n)
    eta = np.cos(arg) @ a
    slope_amp = a * k
    sx = (-np.sin(arg)) @ (slope_amp * np.cos(dirs))
    sy = (-np.sin(arg)) @ (slope_amp * np.sin(dirs))
    tilt_x = np.degrees(np.arctan(sx))
    tilt_y = np.degrees(np.arctan(sy))
    hs = 4 * np.sqrt(np.sum(S * dw))
    comp = dict(a=a, w=w, k=k, ph=ph, dirs=dirs, kp=wp ** 2 / G)
    return eta, tilt_x, tilt_y, hs, comp


def crest_heights(t, comp, az):
    """Sea-surface height at half a dominant wavelength from the buoy toward each gNB."""
    d_obs = np.pi / comp["kp"]
    out = np.empty((len(t), len(az)))
    for c, a_c in enumerate(az):
        shift = comp["k"] * d_obs * np.cos(comp["dirs"] - a_c)
        out[:, c] = np.cos(np.outer(t, comp["w"]) + comp["ph"] - shift) @ comp["a"]
    return out, d_obs


def knife_edge_db(h_excess, d1, lam):
    """ITU-R P.526 single knife-edge diffraction loss approximation."""
    nu = h_excess * np.sqrt(2.0 / (lam * d1))
    J = 6.9 + 20 * np.log10(np.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1)
    return np.where(nu > -0.78, J, 0.0)


def tilt_gain_db(tilt_x, tilt_y, az, hpbw=30.0, floor=-20.0):
    """Gain loss of a tilted collinear antenna toward each gNB azimuth az (rad)."""
    th = tilt_x[:, None] * np.cos(az) + tilt_y[:, None] * np.sin(az)
    return np.maximum(-12.0 * (th / hpbw) ** 2, floor)
