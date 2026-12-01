"""System-model figures (three views): network, physical link, framework."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle
from oceanho.channel import Deployment, two_ray_pl
from oceanho.traces import make_set, DT

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8})
INK, MUTE = "#1f2933", "#6b7280"
BLUE, ORANGE, GREEN, RED = "#2563eb", "#ea580c", "#16a34a", "#dc2626"


def fig_network(path):
    dep = Deployment()
    xs = np.linspace(0, 20e3, 400)
    ys = np.linspace(0, 12e3, 240)
    X, Y = np.meshgrid(xs, ys)
    D = np.sqrt((X[..., None] - dep.xy[:, 0]) ** 2 + (Y[..., None] - dep.xy[:, 1]) ** 2)
    R = -two_ray_pl(D, dep.h, 1.0, dep.lam, 0.25)
    best = R.argmax(2)
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.contourf(X / 1e3, Y / 1e3, R.max(2), levels=14, cmap="Blues", alpha=0.55)
    ax.contour(X / 1e3, Y / 1e3, best, levels=np.arange(dep.C) + 0.5, colors=MUTE, linewidths=0.6)
    ax.fill_between([0, 20], -0.6, 0, color="#d6c7a1")
    ax.text(0.3, -0.45, "Coastline", color=INK, fontsize=8)
    for i, (x, y) in enumerate(dep.xy / 1e3):
        shore = dep.h[i] == 30
        ax.plot(x, y, marker="^" if shore else "s", ms=9, color=ORANGE if shore else GREEN,
                mec="white", mew=1.0, zorder=5)
    tr = make_set(dep, 10, 11, T=7200.0)
    for b in range(10):
        p = tr["pos"][b] / 1e3
        if tr["moored"][b]:
            ax.plot(p[:, 0], p[:, 1], color=RED, lw=1.6)
            ax.plot(p[0, 0], p[0, 1], "o", ms=4, color=RED)
        else:
            ax.plot(p[:, 0], p[:, 1], color=INK, lw=1.0)
            ax.annotate("", xy=p[-1], xytext=p[-60], arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
    ax.annotate("", xy=(17.5, 11.3), xytext=(14.5, 11.3), arrowprops=dict(arrowstyle="->", color=BLUE, lw=2))
    ax.text(14.5, 11.5, "Tidal current", color=BLUE, fontsize=8)
    h = [plt.Line2D([], [], marker="^", ls="", color=ORANGE, label="Shore gNB (30 m)"),
         plt.Line2D([], [], marker="s", ls="", color=GREEN, label="Offshore platform gNB (25 m)"),
         plt.Line2D([], [], color=INK, label="Drifting buoy track (2 h)"),
         plt.Line2D([], [], color=RED, lw=1.6, label="Moored buoy watch circle")]
    ax.legend(handles=h, loc="upper left", fontsize=7.5, frameon=True, framealpha=0.9)
    ax.set_xlabel("Along-shore distance (km)")
    ax.set_ylabel("Offshore distance (km)")
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.6, 12)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_link(path):
    fig = plt.figure(figsize=(7.0, 4.4))
    ax = fig.add_axes([0.05, 0.42, 0.9, 0.56])
    x = np.linspace(0, 100, 600)
    sea = 1.0 * np.sin(2 * np.pi * x / 22 + 1.2) + 0.3 * np.sin(2 * np.pi * x / 9)
    ax.fill_between(x, -3, sea, color="#bfdbfe")
    ax.plot(x, sea, color=BLUE, lw=1)
    # buoy at x=12 in a trough, tilted mast
    bx, by = 12, np.interp(12, x, sea)
    ax.add_patch(Circle((bx, by), 1.3, color=ORANGE, zorder=4))
    tilt = np.radians(14)
    mx, my = bx + 3.5 * np.sin(tilt), by + 3.5 * np.cos(tilt)
    ax.plot([bx, mx], [by, my], color=INK, lw=2, zorder=5)
    ax.plot([bx, bx], [by, by + 3.5], color=MUTE, lw=0.8, ls=":")
    ax.text(bx + 1.6, by + 3.0, r"$\theta(t)$", fontsize=9)
    ax.annotate("", xy=(bx - 2.2, by + 3.4), xytext=(bx - 2.2, by - 0.1),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    ax.text(0.5, by + 4.6, r"$h_r(t)=h_0+\eta(t)$", fontsize=8)
    # gNB tower
    ax.plot([96, 96], [-0.5, 14], color=INK, lw=3)
    ax.plot(96, 14, marker="^", ms=12, color=GREEN)
    ax.text(80, 14.6, r"gNB $c$ (height $h_c$)", fontsize=8)
    ax.plot([mx, 96], [my, 14], color=INK, lw=1.2)
    ax.text(55, 10.2, "Direct path", fontsize=8)
    rx = 30
    ax.plot([mx, rx, 96], [my, np.interp(rx, x, sea), 14], color=MUTE, lw=1.0, ls="--")
    ax.text(48, 3.2, r"Sea-reflected path ($\Gamma$, $\rho_s$)", fontsize=8, color=MUTE)
    # crest obstruction
    cx = 23.5
    ax.annotate("Wave crest at $d_{obs}$\n(knife-edge loss $J(\\nu)$)", xy=(cx, np.interp(cx, x, sea)),
                xytext=(40, 6.0), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 16)
    ax.axis("off")
    # inset: simulated RSRP of two cells for a moored edge buoy
    dep = Deployment()
    tr = make_set(dep, 6, 3, T=240.0, U=11.0, moored=True)
    b = 0
    r = tr["rsrp"][b]
    top = np.argsort(-tr["rsrp_ls"][b].mean(0))[:2]
    t = np.arange(r.shape[0]) * DT
    ax2 = fig.add_axes([0.1, 0.09, 0.85, 0.28])
    for c, col, lab in ((top[0], BLUE, "Cell A"), (top[1], ORANGE, "Cell B")):
        ax2.plot(t, r[:, c], color=col, lw=0.8, label=lab + " instantaneous")
        ax2.plot(t, tr["rsrp_ls"][b][:, c], color=col, lw=1.8, ls="--", label=lab + " large-scale")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("RSRP (dBm)")
    ax2.legend(ncol=4, fontsize=6.8, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.97))
    ax2.set_xlim(0, 240)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def box(ax, x, y, w, h, txt, fc, fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=INK, lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, txt=None):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=0.9, color=INK))
    if txt:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.08, txt, fontsize=6.5, ha="center", color=MUTE)


def fig_framework(path):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(-0.6, 7.2)
    ax.axis("off")
    S, P, M, D, O = "#e0f2fe", "#fef3c7", "#ede9fe", "#dcfce7", "#fee2e2"
    fs = 6.4
    box(ax, 0.1, 5.3, 2.3, 1.3, "RRM measurements\nL1 RSRP to L3 filter\nserving + neighbours", S, fs)
    box(ax, 0.1, 3.7, 2.3, 1.3, "GNSS drift kinematics\nposition, velocity", S, fs)
    box(ax, 0.1, 2.1, 2.3, 1.3, "IMU sea-state proxies\nheave std, tilt RMS", S, fs)
    box(ax, 2.8, 2.1, 2.3, 4.5, "Preprocessing\n\ncandidate list $C_t$\nrelative L3 RSRP\nRSRP slopes\nradial velocity\nlog-distance\ntwo-ray prior\nprior change at $t+H_1$\nz-score, window $W$", P, fs)
    box(ax, 5.5, 2.1, 2.1, 4.5, "Temporal attention\nencoder\n\nstep embedding\n+ position code\nquery = latest step\nsoftmax weights\nfusion layer\n\ntarget head $\\mathbf{p}_t$\nimminence head $q_t$", M, fs)
    box(ax, 8.0, 4.6, 2.0, 2.0, "Sea-state bin $b_t$\n(calm / moderate\n/ rough, from IMU)\nper-bin LTT,\nconformal $\\hat{q}_b,\\ \\tau_{r,b}$", D, fs)
    box(ax, 8.0, 2.1, 2.0, 2.0, "Online offsets\n$\\theta_t$ (stay)\n$\\phi_t$ (relax)\n$\\psi_t$ (CHO set)", O, fs)
    box(ax, 10.4, 5.15, 1.75, 1.45, "Stay gate /\nproactive HO", D, fs)
    box(ax, 10.4, 3.45, 1.75, 1.45, "Conformal CHO\nset $\\mathcal{S}_t$\n(prepare only)", D, fs)
    box(ax, 10.4, 1.75, 1.75, 1.45, "Relaxation\ncontrol\n0.4 s / 3.2 s", D, fs)
    box(ax, 12.45, 3.45, 1.65, 3.15, "Radio actions\n\nHO execution\nCHO preparation\nabstain: CHO\nfallback\nRRM period", "#f3f4f6", fs)
    box(ax, 2.8, -0.45, 7.2, 1.2, "Delayed self-labels (after 23 s and 50 s): the buoy re-labels its own\npast decisions from stored L3 averages and feeds the errors\nback to the online offsets", O, fs)
    for y in (5.95, 4.35, 2.75):
        arrow(ax, (2.4, y), (2.8, y))
    arrow(ax, (5.1, 4.35), (5.5, 4.35))
    arrow(ax, (7.6, 5.6), (8.0, 5.6))
    arrow(ax, (7.6, 3.1), (8.0, 3.1))
    arrow(ax, (9.0, 4.1), (9.0, 4.6))
    arrow(ax, (10.0, 5.6), (10.4, 5.85))
    arrow(ax, (10.0, 5.0), (10.4, 4.2))
    arrow(ax, (10.0, 4.75), (10.4, 2.5))
    arrow(ax, (12.15, 5.85), (12.45, 5.85))
    arrow(ax, (12.15, 4.15), (12.45, 4.15))
    ax.plot([12.15, 12.3, 12.3], [2.45, 2.45, 3.45], color=INK, lw=0.9)
    ax.annotate("", xy=(12.45, 3.6), xytext=(12.3, 3.45), arrowprops=dict(arrowstyle="->", lw=0.9, color=INK))
    ax.plot([13.25, 13.25], [3.45, 0.15], color=MUTE, lw=0.8, ls="--")
    ax.annotate("", xy=(10.0, 0.15), xytext=(13.25, 0.15), arrowprops=dict(arrowstyle="->", lw=0.8, color=MUTE, ls="--"))
    ax.annotate("", xy=(9.0, 2.1), xytext=(9.0, 0.75), arrowprops=dict(arrowstyle="->", lw=0.8, color=MUTE, ls="--"))
    ax.text(10.55, 0.3, "decisions logged", fontsize=6.0, color=MUTE)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)
    fig_network("figures/fig1_network.png")
    fig_link("figures/fig2_link.png")
    fig_framework("figures/fig3_framework.png")
    print("ok")
