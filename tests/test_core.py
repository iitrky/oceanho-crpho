"""Unit tests: gradients, conformal guarantees and an engine smoke test."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from oceanho.model import TemporalAttentionNet
from oceanho.conformal import ltt_threshold, mondrian_lower
from oceanho.channel import Deployment
from oceanho.traces import make_set
from oceanho.engine import run, Policy


def test_gradients():
    r = np.random.default_rng(1)
    for att in (True, False):
        net = TemporalAttentionNet(F=6, W=5, d=4, attention=att, seed=3)
        X, y = r.normal(size=(7, 5, 6)), r.integers(0, 4, 7)
        z, cw = r.integers(0, 2, 7).astype(float), np.ones(4)
        _, g = net.loss_grad(X, y, z, cw)
        for k in net.p:
            idx = tuple(r.integers(0, s) for s in net.p[k].shape)
            old = net.p[k][idx]
            net.p[k][idx] = old + 1e-6
            lp, _ = net.loss_grad(X, y, z, cw)
            net.p[k][idx] = old - 1e-6
            lm, _ = net.loss_grad(X, y, z, cw)
            net.p[k][idx] = old
            num = (lp - lm) / 2e-6
            assert abs(num - g[k][idx]) <= 1e-5 + 1e-4 * abs(num), k


def test_ltt_controls_risk():
    r = np.random.default_rng(0)
    viol = 0
    for _ in range(200):
        conf = r.uniform(0.3, 1.0, 4000)
        err = (r.random(4000) > conf).astype(int)          # P(error | conf) = 1 - conf
        lam, _ = ltt_threshold(conf, err, alpha=0.10, delta=0.05)
        true_risk = np.mean(1 - conf[conf >= lam]) if lam <= 1 else 0.0
        viol += true_risk > 0.10
    assert viol / 200 <= 0.05 + 0.03


def test_mondrian_coverage():
    r = np.random.default_rng(0)
    miss = []
    for _ in range(300):
        cal, new = r.beta(5, 2, 500), r.beta(5, 2, 2000)
        t = mondrian_lower(cal, 0.05)
        miss.append(np.mean(new < t))
    assert np.mean(miss) <= 0.05 + 0.005


def test_online_bound_adversarial():
    """Proposition 3: delayed online update keeps long-run error below target + excess, for an adversarial stream."""
    r = np.random.default_rng(3)
    T, D, gamma, eps, theta_bar = 20000, 23, 0.05, 0.005, 0.5
    theta, pend, errs = 0.0, [], []
    for t in range(T):
        accept = theta < theta_bar                       # theta >= theta_bar means no acceptance
        p_err = 0.9 if (t // 2000) % 2 else 0.001        # regime switches every 2000 steps
        e = float(accept and r.random() < p_err)
        errs.append(e)
        pend.append(e)
        if len(pend) > D:
            theta += gamma * (pend.pop(0) - eps)
    bound = eps + (theta_bar + gamma * (D + 1)) / (gamma * T)
    assert np.mean(errs) <= bound + 1e-9, (np.mean(errs), bound)


def test_engine_online_sets():
    dep = Deployment()
    tr = make_set(dep, 3, 1, T=600.0, storm=(5.0, 12.0))

    class Dummy:
        ftype = "full"
        def proba(self, X):
            P = np.zeros((len(X), 4)); P[:, 0] = 0.9; P[:, 1] = 0.06; P[:, 2] = 0.04
            return P, np.full(len(X), 0.01)
    res = run(tr, dep, Policy("pred", 4.0, 0.64, predictor=Dummy(), lam_ho=1.01, lam_stay=0.95,
                               relax="pred", t_relax=0.05, q_set=0.93, online=True))
    assert np.all(np.isfinite(res["energy"])) and res["th_q"] is not None


def test_engine_smoke():
    dep = Deployment()
    tr = make_set(dep, 4, 0, T=300.0)
    res = run(tr, dep, Policy("cho", 3.0, 0.32))
    for k in ("ho", "hof", "rlf", "energy", "se"):
        assert np.all(np.isfinite(res[k]))
    assert np.all(res["energy"] > 0)


if __name__ == "__main__":
    for f in (test_gradients, test_ltt_controls_risk, test_mondrian_coverage, test_online_bound_adversarial,
              test_engine_online_sets, test_engine_smoke):
        f()
        print("ok", f.__name__)
