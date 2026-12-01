"""Paired Wilcoxon signed-rank tests on per-buoy outcomes (STATS=1 runs of run_experiments.py).

Each test buoy is evaluated under every scheme with the same trace and seed, so outcomes are
paired per buoy. Buoys from all seeds are pooled (n = 60 x number of seeds). p-values are
two-sided and Holm-corrected within each metric across the compared schemes.
Usage: python stats_tests.py r3/s0/perbuoy_seed0.npz r3/s1/perbuoy_seed1.npz ... [--out results/stats.json]
"""
import argparse
import json

import numpy as np
from scipy.stats import wilcoxon

METRICS = {"Failures/h": lambda d: d["hof"] + d["rlf"], "Outage s/h": lambda d: d["out"],
           "Energy J/h": lambda d: d["energy"], "HO/h": lambda d: d["ho"], "Prep/h": lambda d: d["prep"]}


def load(paths):
    pooled = {}
    for p in paths:
        z = np.load(p)
        for key in z.files:
            name, k = key.split("|")
            pooled.setdefault(name, {}).setdefault(k, []).append(z[key])
    return {n: {k: np.concatenate(v) for k, v in d.items()} for n, d in pooled.items()}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def compare(data, ref, others):
    out = {}
    for mname, f in METRICS.items():
        a = f(data[ref])
        rows, ps = [], []
        for o in others:
            b = f(data[o])
            d = a - b
            if np.allclose(d, 0):
                p, rbc = 1.0, 0.0
            else:
                res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
                p = float(res.pvalue)
                nz = d[d != 0]
                ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
                rbc = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())  # rank-biserial
            rows.append(dict(scheme=o, mean_ref=float(a.mean()), mean_other=float(b.mean()),
                             median_diff=float(np.median(d)), win=float(np.mean(d < 0)),
                             loss=float(np.mean(d > 0)), rbc=rbc, p=p))
            ps.append(p)
        for r, pa in zip(rows, holm(ps)):
            r["p_holm"] = float(pa)
        out[mname] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="results/stats.json")
    a = ap.parse_args()
    data = load(a.files)
    n = len(next(iter(data["Proposed"].values())))
    base = ["A3-Robust-Edge", "CHO", "DNN-PHO", "HGB-PHO", "CR-PHO (offline)"]
    abl = ["w/o attention", "w/o physics", "w/o sea-state bins", "w/o stay gate", "w/o online adaptation"]
    res = {"n_buoys": n, "baselines": compare(data, "Proposed", base), "ablations": compare(data, "Proposed", abl)}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for grp in ("baselines", "ablations"):
        print(f"== CR-PHO+ vs {grp} (n = {n} paired buoys) ==")
        for m, rows in res[grp].items():
            for r in rows:
                print(f"{m:11s} {r['scheme']:22s} {r['mean_ref']:8.3f} vs {r['mean_other']:8.3f}  "
                      f"win {r['win']:.2f} loss {r['loss']:.2f}  r={r['rbc']:+.2f}  p_holm={r['p_holm']:.2e}")


if __name__ == "__main__":
    main()
