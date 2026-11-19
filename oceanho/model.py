"""Drift- and wave-aware temporal attention predictor (pure NumPy, manual backprop).

Two heads share one encoder:
  * target head  : class over the candidate list {stay, n1, n2, n3} at horizon H1
  * imminence head: P(handover needed within H2) for measurement-relaxation control
"""
import numpy as np


class TemporalAttentionNet:
    def __init__(self, F, W, d=32, n_cls=4, attention=True, seed=0):
        r = np.random.default_rng(seed)
        s = lambda a, b: r.normal(0, np.sqrt(1.0 / a), size=(a, b))
        self.p = dict(We=s(F, d), be=np.zeros(d), Pe=r.normal(0, 0.02, (W, d)),
                      Wq=s(d, d), Wk=s(d, d), Wv=s(d, d),
                      Wz=s(2 * d, d), bz=np.zeros(d),
                      Wo=s(d, n_cls), bo=np.zeros(n_cls),
                      Ws=s(d, 1), bs=np.zeros(1))
        self.d, self.attention = d, attention
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.T = 1.0  # temperature (post-hoc)

    def forward(self, X):
        p, d = self.p, self.d
        H = np.tanh(X @ p["We"] + p["be"] + p["Pe"])
        Hl = H[:, -1]
        q = Hl @ p["Wq"]
        K = H @ p["Wk"]
        V = H @ p["Wv"]
        if self.attention:
            s = np.einsum("bwd,bd->bw", K, q) / np.sqrt(d)
            s -= s.max(1, keepdims=True)
            a = np.exp(s)
            a /= a.sum(1, keepdims=True)
        else:
            a = np.full(H.shape[:2], 1.0 / H.shape[1])
        c = np.einsum("bw,bwd->bd", a, V)
        U = np.concatenate([c, Hl], 1)
        Z = np.tanh(U @ p["Wz"] + p["bz"])
        logits = Z @ p["Wo"] + p["bo"]
        soon = (Z @ p["Ws"] + p["bs"])[:, 0]
        cache = (X, H, Hl, q, K, V, a, c, U, Z)
        return logits, soon, cache

    def predict(self, X, bs=4096):
        P, S, A = [], [], []
        for i in range(0, len(X), bs):
            lg, sn, cache = self.forward(X[i:i + bs])
            lg = lg / self.T
            lg -= lg.max(1, keepdims=True)
            e = np.exp(lg)
            P.append(e / e.sum(1, keepdims=True))
            S.append(1 / (1 + np.exp(-sn)))
            A.append(cache[6])
        return np.concatenate(P), np.concatenate(S), np.concatenate(A)

    def loss_grad(self, X, y, z, cw, lam=0.5):
        p, d = self.p, self.d
        logits, soon, (X, H, Hl, q, K, V, a, c, U, Z) = self.forward(X)
        B = len(X)
        lg = logits - logits.max(1, keepdims=True)
        P = np.exp(lg)
        P /= P.sum(1, keepdims=True)
        w = cw[y]
        loss = -(w * np.log(P[np.arange(B), y] + 1e-12)).sum() / w.sum()
        sg = 1 / (1 + np.exp(-soon))
        loss += lam * -np.mean(z * np.log(sg + 1e-12) + (1 - z) * np.log(1 - sg + 1e-12))
        g = {}
        dl = P.copy()
        dl[np.arange(B), y] -= 1
        dl *= (w / w.sum())[:, None]
        ds_ = (lam * (sg - z) / B)[:, None]
        g["Wo"] = Z.T @ dl
        g["bo"] = dl.sum(0)
        g["Ws"] = Z.T @ ds_
        g["bs"] = ds_.sum(0)
        dZ = dl @ p["Wo"].T + ds_ @ p["Ws"].T
        dP = dZ * (1 - Z ** 2)
        g["Wz"] = U.T @ dP
        g["bz"] = dP.sum(0)
        dU = dP @ p["Wz"].T
        dc, dHl = dU[:, :d], dU[:, d:].copy()
        dV = a[:, :, None] * dc[:, None, :]
        dH = np.einsum("bwd,ed->bwe", dV, p["Wv"])
        g["Wv"] = np.einsum("bwd,bwe->de", H, dV)
        if self.attention:
            da = np.einsum("bwd,bd->bw", V, dc)
            dsc = a * (da - (a * da).sum(1, keepdims=True))
            dK = dsc[:, :, None] * q[:, None, :] / np.sqrt(d)
            dq = np.einsum("bw,bwd->bd", dsc, K) / np.sqrt(d)
            g["Wk"] = np.einsum("bwd,bwe->de", H, dK)
            dH += np.einsum("bwd,ed->bwe", dK, p["Wk"])
            g["Wq"] = Hl.T @ dq
            dHl += dq @ p["Wq"].T
        else:
            g["Wk"] = np.zeros_like(p["Wk"])
            g["Wq"] = np.zeros_like(p["Wq"])
        dH[:, -1] += dHl
        dE = dH * (1 - H ** 2)
        g["We"] = np.einsum("bwf,bwd->fd", X, dE)
        g["be"] = dE.sum((0, 1))
        g["Pe"] = dE.sum(0)
        return loss, g

    def step(self, g, lr=2e-3, b1=0.9, b2=0.999, wd=1e-5):
        self.t += 1
        for k in self.p:
            gk = g[k] + wd * self.p[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def fit(self, X, y, z, Xv=None, yv=None, epochs=10, bs=512, lr=2e-3, seed=0, verbose=False):
        r = np.random.default_rng(seed)
        cnt = np.bincount(y, minlength=4).astype(float)
        cw = (cnt.sum() / (4 * np.maximum(cnt, 1))) ** 0.5
        hist = []
        for ep in range(epochs):
            idx = r.permutation(len(X))
            L = []
            lr_e = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
            for i in range(0, len(X), bs):
                j = idx[i:i + bs]
                l, g = self.loss_grad(X[j], y[j], z[j], cw)
                self.step(g, lr=lr_e)
                L.append(l)
            acc = None
            if Xv is not None:
                P, _, _ = self.predict(Xv)
                acc = (P.argmax(1) == yv).mean()
            hist.append((float(np.mean(L)), acc))
            if verbose:
                print(f"  epoch {ep} loss {np.mean(L):.4f} val_acc {acc}")
        return hist

    def fit_temperature(self, Xc, yc):
        lg = np.concatenate([self.forward(Xc[i:i + 4096])[0] for i in range(0, len(Xc), 4096)])
        best = (1e9, 1.0)
        for T in np.linspace(0.5, 4.0, 71):
            l = lg / T
            l = l - l.max(1, keepdims=True)
            nll = -(l[np.arange(len(yc)), yc] - np.log(np.exp(l).sum(1))).mean()
            best = min(best, (nll, T))
        self.T = best[1]
        return self.T


def grad_check():
    r = np.random.default_rng(1)
    for att in (True, False):
        net = TemporalAttentionNet(F=6, W=5, d=4, attention=att, seed=3)
        X = r.normal(size=(7, 5, 6))
        y = r.integers(0, 4, 7)
        z = r.integers(0, 2, 7).astype(float)
        cw = np.ones(4)
        _, g = net.loss_grad(X, y, z, cw)
        worst = 0
        for k in net.p:
            for _ in range(3):
                idx = tuple(r.integers(0, s) for s in net.p[k].shape)
                old = net.p[k][idx]
                net.p[k][idx] = old + 1e-5
                lp, _ = net.loss_grad(X, y, z, cw)
                net.p[k][idx] = old - 1e-5
                lm, _ = net.loss_grad(X, y, z, cw)
                net.p[k][idx] = old
                num = (lp - lm) / 2e-5
                if abs(num) + abs(g[k][idx]) > 1e-9:
                    worst = max(worst, abs(num - g[k][idx]) / (abs(num) + abs(g[k][idx])))
        print("attention" if att else "mean-pool", "max rel grad err", worst)


if __name__ == "__main__":
    grad_check()
