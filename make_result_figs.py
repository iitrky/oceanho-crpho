"""Aggregate results.json across seeds -> tables (markdown) and figures."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, MUTE, GRID = "#1f2933", "#6b7280", "#e5e7eb"
PROP, BASE, ACC = "#2563eb", "#9ca3af", "#ea580c"

R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/results.json"))
seeds = sorted(R)
MAIN = ["A3-Std", "A3-Robust", "A3-Rel16", "A3-Robust-Edge", "CHO", "KF-PHO", "DNN-PHO", "HGB-PHO",
        "CR-PHO (offline)", "Proposed"]
ABL = ["Proposed", "w/o online adaptation", "w/o sea-state bins", "w/o conformal CHO sets", "w/o attention",
       "w/o physics", "w/o risk control", "w/o stay gate", "w/o relaxation"]
OODS = (("very_rough", "U = 15 m/s"), ("fast_tide", "Tide 2.6 m/s"), ("new_layout", "New layout"), ("storm", "Storm 5 to 15 m/s"))


def agg(path):
    vals = []
    for s in seeds:
        v = R[s]
        for p in path:
            v = v[p]
        vals.append(v)
    a = np.array(vals, float)
    return np.nanmean(a), (np.nanstd(a) if len(a) > 1 else 0.0)


def f(m, s, d=2):
    return f"{m:.{d}f} ± {s:.{d}f}"


def table_main():
    cols = [("ho", "HO/h", 1), ("pp_ratio", "Ping-pong", 2), ("hof", "HOF/h", 2), ("rlf", "RLF/h", 2),
            ("out", "Outage s/h", 2), ("lowsinr", "SINR<\u22123 dB s/h", 1), ("prep", "Prep/h", 0), ("energy", "Energy J/h", 1)]
    lines = ["| Scheme | " + " | ".join(c[1] for c in cols) + " |", "| --- " * (len(cols) + 1) + "|"]
    for p in MAIN:
        row = [f(*agg(["policy", p, k]), d) for k, _, d in cols]
        lines.append(f"| {p} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def table_abl():
    cols = [("ho", "HO/h", 1), ("pp_ratio", "Ping-pong", 2), ("fail", "Failures/h", 2), ("out", "Outage s/h", 2),
            ("lowsinr", "SINR<−3 dB s/h", 1), ("relax", "Relaxed share", 2), ("energy", "Energy J/h", 1)]
    lines = ["| Variant | " + " | ".join(c[1] for c in cols) + " |", "| --- " * (len(cols) + 1) + "|"]
    for p in ABL:
        lines.append(f"| {p} | " + " | ".join(f(*agg(["policy", p, k]), d) for k, _, d in cols) + " |")
    return "\n".join(lines)


def table_pred():
    cols = [("acc", "Accuracy", 3), ("macro_f1", "Macro-F1", 3), ("ece", "ECE", 4), ("acc_pos", "Acc. on HO labels", 3),
            ("cov_stay", "Stay coverage", 3), ("risk_stay", "Stay risk", 4), ("relax_rate", "Relax rate", 3), ("relax_miss", "Relax miss", 3)]
    names = {"prop": "CR-PHO predictor", "noatt": "w/o attention", "nophys": "w/o physics", "dnn": "DNN-PHO", "hgb": "HGB-PHO"}
    lines = ["| Model | " + " | ".join(c[1] for c in cols) + " |", "| --- " * (len(cols) + 1) + "|"]
    for k, n in names.items():
        row = []
        for c, _, d in cols:
            m, s = agg(["pred", k, c])
            row.append("n/a" if np.isnan(m) or (k in ("dnn", "hgb") and c in ("cov_stay", "risk_stay", "relax_rate", "relax_miss")) else f(m, s, d))
        lines.append(f"| {n} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def table_robust_ood():
    cols = [("ho", "HO/h", 1), ("fail", "Failures/h", 2), ("out", "Outage s/h", 2), ("energy", "Energy J/h", 1)]
    lines = ["| Condition | Scheme | " + " | ".join(c[1] for c in cols) + " |", "| --- " * (len(cols) + 2) + "|"]
    for cond, lab in (("noise3dB", "L1 error 3 dB"), ("gnss_off", "GNSS velocity lost")):
        for p in ("A3-Robust-Edge", "CHO", "CR-PHO (offline)", "Proposed"):
            lines.append(f"| {lab} | {p} | " + " | ".join(f(*agg(["robust", f"{p}|{cond}", k]), d) for k, _, d in cols) + " |")
    for cond, lab in OODS:
        for p in ("A3-Std", "A3-Robust-Edge", "CHO", "HGB-PHO", "CR-PHO (offline)", "Proposed"):
            lines.append(f"| {lab} | {p} | " + " | ".join(f(*agg(["ood", cond, p, k]), d) for k, _, d in cols) + " |")
    return "\n".join(lines)


def table_ood_pred():
    cols = [("acc", "Accuracy", 3), ("ece", "ECE", 4), ("risk_stay", "Stay risk", 4), ("cov_stay", "Stay coverage", 3), ("relax_miss", "Relax miss", 3)]
    lines = ["| Test set | " + " | ".join(c[1] for c in cols) + " |", "| --- " * (len(cols) + 1) + "|"]
    lines.append("| In-distribution | " + " | ".join(f(*agg(["pred", "prop", c]), d) for c, _, d in cols) + " |")
    for cond, lab in OODS:
        lines.append(f"| {lab} | " + " | ".join(f(*agg(["ood", cond, "pred", c]), d) for c, _, d in cols) + " |")
    return "\n".join(lines)


def table_audit():
    cols = [("stay_joint", "Stay error (target 0.005)", 4), ("relax_miss", "Relax miss (target 0.05)", 3),
            ("set_cov", "CHO-set coverage (target 0.95)", 3), ("fail", "Failures/h", 2), ("energy", "Energy J/h", 1)]
    lines = ["| Test set | Scheme | " + " | ".join(c[1] for c in cols) + " |", "| --- " * (len(cols) + 2) + "|"]
    rows = [("In-distribution", ["policy"])] + [(lab, ["ood", c]) for c, lab in OODS]
    for lab, path in rows:
        for p in ("CR-PHO (offline)", "w/o online adaptation", "Proposed"):
            vals = []
            for c, _, d in cols:
                m, sd = agg(path + [p, c])
                vals.append("n/a" if np.isnan(m) else f(m, sd, d))
            lines.append(f"| {lab} | {p} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def table_sets():
    s0 = seeds[0]
    sw = R[s0].get("set_sweep", {})
    lines = ["| \u03b1_set | Prep/h | CHO-set coverage | Unprepared HO/h | Failures/h | Energy J/h |", "| --- " * 6 + "|"]
    for al, v in sw.items():
        lines.append(f"| {al} | {v['prep']:.0f} | {v['set_cov']:.3f} | {v['unprep']:.2f} | {v['fail']:.2f} | {v['energy']:.1f} |")
    return "\n".join(lines)


def fig_storm(path):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for s in seeds:
        d = R[s]["ood"]["storm"]
        for key, ax, lab in (("th_st_trace", axs[0], "Stay threshold \u03bb_st"), ("th_r_trace", axs[1], "Relax threshold \u03c4_r")):
            on = np.array(d["Proposed"][key])
            off = np.array(d["w/o online adaptation"][key])
            t = np.arange(len(on)) * 60 / 60.0
            ax.plot(t, on, color=PROP, lw=1.2, label="CR-PHO+ (online)" if s == seeds[0] else None)
            ax.plot(t, off, color=BASE, lw=1.2, ls="--", label="Offline bins only" if s == seeds[0] else None)
            ax.set_title(lab, fontsize=8.5, loc="left")
            ax.set_xlabel("Time (min); wind 5 \u2192 15 m/s")
    axs[0].legend(fontsize=6.5, frameon=False)
    ax = axs[2]
    names = [("CR-PHO (offline)", BASE, "Offline v1"), ("w/o online adaptation", "#fdba74", "Bins, no online"), ("Proposed", PROP, "CR-PHO+")]
    x = np.arange(len(OODS) + 1)
    wdt = 0.26
    for j, (p, c, lab) in enumerate(names):
        vals = [agg(["policy", p, "relax_miss"])[0]] + [agg(["ood", o, p, "relax_miss"])[0] for o, _ in OODS]
        ax.bar(x + (j - 1) * wdt, vals, wdt, color=c, label=lab)
    ax.axhline(0.05, color=ACC, ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["In-dist.", "U=15", "Tide", "Layout", "Storm"], fontsize=7)
    ax.set_title("Relaxation miss rate", fontsize=8.5, loc="left")
    ax.legend(fontsize=6.2, frameon=False)
    for a in axs:
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_main(path):
    names = MAIN
    short = ["A3-Std", "A3-Rob.", "A3-R16", "A3-Rob.\n-Edge", "CHO", "KF-PHO", "DNN-PHO", "HGB-PHO", "CR-PHO\noffline", "CR-PHO+"]
    col = [PROP if n == "Proposed" else BASE for n in names]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, key, lab, logy in ((axs[0], "fail", "HOF + RLF per hour", True), (axs[1], "out", "Outage (s per hour)", True)):
        m = np.array([agg(["policy", n, key])[0] for n in names])
        s = np.array([agg(["policy", n, key])[1] for n in names])
        ax.bar(range(len(names)), m, yerr=s, color=col, width=0.7, error_kw=dict(lw=0.7, capsize=1.5))
        if logy:
            ax.set_yscale("log")
        ax.set_title(lab, fontsize=8.5, loc="left")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(short, rotation=90, fontsize=7)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    ax = axs[2]
    bottoms = np.zeros(len(names))
    for key, c, lab in (("e_meas", "#93c5fd", "Measurement"), ("e_sig", "#fdba74", "Signalling"), ("e_ul", "#86efac", "Uplink")):
        m = np.array([agg(["policy", n, key])[0] for n in names])
        ax.bar(range(len(names)), m, bottom=bottoms, color=c, width=0.7, label=lab)
        bottoms += m
    ax.set_title("Radio energy (J per hour)", fontsize=8.5, loc="left")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short, rotation=90, fontsize=7)
    ax.set_ylim(0, 82)
    ax.legend(fontsize=6.3, frameon=False, loc="upper center", ncol=3, handlelength=1.0, columnspacing=0.8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_seastate(path):
    pols = [("A3-Std", "#9ca3af", "o"), ("A3-Robust-Edge", ACC, "s"), ("CHO", "#6b7280", "^"), ("Proposed", PROP, "D")]
    bins = ["calm", "moderate", "rough"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, key, lab in zip(axs, ("ho", "fail", "energy"), ("Handovers per hour", "HOF + RLF per hour", "Energy (J per hour)")):
        for p, c, mk in pols:
            ys, es = [], []
            for b in bins:
                vals = []
                for s in seeds:
                    d = R[s]["policy"][p].get(b)
                    if d:
                        vals.append(d["hof"] + d["rlf"] if key == "fail" else d[key])
                ys.append(np.mean(vals))
                es.append(np.std(vals))
            ax.errorbar(range(3), ys, yerr=es, color=c, marker=mk, ms=4, lw=1.4, capsize=2,
                        label=p.replace("Proposed", "CR-PHO+"))
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Calm\nU<6", "Moderate\n6–10", "Rough\nU>10"], fontsize=7)
        if key == "ho":
            ax.set_yscale("log")
        elif key == "fail":
            ax.set_yscale("symlog", linthresh=0.1)
            ax.set_ylim(0, None)
        ax.set_title(lab, fontsize=8.5, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axs[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_calib(path):
    s0 = seeds[0]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axs[0]
    for key, c, lab in (("rel_raw", BASE, "Before scaling"), ("rel_ts", PROP, "After scaling")):
        r = np.array(R[s0][key])
        ax.plot(r[:, 0], r[:, 1], marker="o", ms=3, color=c, label=lab)
    ax.plot([0, 1], [0, 1], ls="--", color=MUTE, lw=0.8)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability (seed %s)" % s0, fontsize=8.5, loc="left")
    ax.legend(fontsize=6.5, frameon=False)
    ax = axs[1]
    for s in seeds:
        rc = np.array(R[s]["risk_cov"], float)
        ax.plot(rc[:, 0], rc[:, 2], color=PROP, alpha=0.8, lw=1.2)
    ax.axhline(0.10, color=ACC, ls="--", lw=1)
    ax.text(0.32, 0.115, "α_HO = 0.10", color=ACC, fontsize=7)
    ax.set_xlabel("Threshold λ")
    ax.set_ylabel("Selective error of HO decisions")
    ax.set_title("HO risk vs threshold (test)", fontsize=8.5, loc="left")
    ax = axs[2]
    W = len(R[s0]["att_pos"])
    lags = np.arange(-W + 1, 1)
    ax.plot(lags, np.mean([R[s]["att_pos"] for s in seeds], 0), color=PROP, marker="o", ms=3, label="HO-label epochs")
    ax.plot(lags, np.mean([R[s]["att_neg"] for s in seeds], 0), color=BASE, marker="s", ms=3, label="Stay-label epochs")
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Mean attention weight")
    ax.set_title("Temporal attention profile", fontsize=8.5, loc="left")
    ax.legend(fontsize=6.5, frameon=False)
    for a in axs:
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    out = []
    out.append("## Main\n" + table_main())
    out.append("## Ablation\n" + table_abl())
    out.append("## Pred\n" + table_pred())
    out.append("## Robust/OOD\n" + table_robust_ood())
    out.append("## OOD pred\n" + table_ood_pred())
    out.append("## Audit\n" + table_audit())
    out.append("## Sets\n" + table_sets())
    for s in seeds:
        out.append(f"seed {s} thr {R[s]['thr']} T {R[s]['T']:.3f} ece_raw {R[s]['ece_raw']:.4f}")
    open("results/tables.md", "w").write("\n\n".join(out))
    fig_main("figures/fig4_main.png")
    fig_seastate("figures/fig5_seastate.png")
    fig_calib("figures/fig6_calib.png")
    fig_storm("figures/fig7_storm.png")
    print("\n\n".join(out))
