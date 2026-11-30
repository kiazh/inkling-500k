"""Probe 2: where the output error lives (K vs V), mean removal, and the PQ frontier."""
import os, time
import numpy as np
from common import Dump, relerr, report, fmt, OUT, NQ, NKV, NH, D
from probe import quant_blockwise, wht

os.makedirs(OUT, exist_ok=True)


def kmeans(X, k, iters=15, seed=0, sample=8192):
    rng = np.random.default_rng(seed)
    if X.shape[0] > sample:
        X = X[rng.choice(X.shape[0], sample, replace=False)]
    X = np.ascontiguousarray(X, np.float32)
    x2 = (X * X).sum(1)
    C = np.empty((k, X.shape[1]), np.float32)
    C[0] = X[rng.integers(X.shape[0])]
    d2 = ((X - C[0]) ** 2).sum(1)
    for i in range(1, k):
        p = d2 / max(d2.sum(), 1e-30)
        C[i] = X[rng.choice(X.shape[0], p=p)]
        d2 = np.minimum(d2, ((X - C[i]) ** 2).sum(1))
    for _ in range(iters):
        c2 = (C * C).sum(1)
        lab = np.empty(X.shape[0], np.int32)
        for a in range(0, X.shape[0], 8192):
            x = X[a:a + 8192]
            lab[a:a + 8192] = ((x * x).sum(1)[:, None] - 2.0 * (x @ C.T) + c2[None, :]).argmin(1)
        for i in range(k):
            m = lab == i
            if m.any():
                C[i] = X[m].mean(0)
    return C


def fit_pq(X, nsplit, bits, seed=0):
    n, d = X.shape
    dim = d // nsplit
    k = 1 << bits
    return np.stack([kmeans(X[:, s * dim:(s + 1) * dim], k, seed=seed + s)
                     for s in range(nsplit)])


def pq_roundtrip(X, cents, batch=65536):
    n, d = X.shape
    nsplit = cents.shape[0]
    dim = d // nsplit
    Z = X.reshape(n, nsplit, dim)
    out = np.empty_like(X)
    for s in range(nsplit):
        c = cents[s]; c2 = (c * c).sum(1)
        lab = np.empty(n, np.int32)
        for a in range(0, n, batch):
            z = Z[a:a + batch, s, :]
            lab[a:a + batch] = ((z * z).sum(1)[:, None] - 2.0 * (z @ c.T) + c2[None, :]).argmin(1)
        out[:, s * dim:(s + 1) * dim] = c[lab]
    return out


def ev(d, outs, K, V, tag, B, tlist=None):
    t0 = time.time()
    e = d.eval_with(outs, K, V, tlist)
    r = report(e, tag); r["B"] = B
    print(fmt(r) + f"  B/key {B:.1f}  ({time.time()-t0:.1f}s)")
    return r


def main():
    R = wht()
    t0 = time.time()
    d = Dump(); z = np.load(os.path.join(OUT, "refs.npz")); outs = z["out"]
    print(f"loaded {time.time()-t0:.1f}s")

    vm = d.V[:, :d.valid[-1]].mean(1)
    num = ((outs - vm[None, :, None, :]) ** 2).sum(-1)
    den = (outs ** 2).sum(-1)
    rr = np.sqrt(num / den)
    print(f"out residual share (out - mean_V): mean {rr.mean()*100:.1f}%  "
          f"p10 {np.percentile(rr,10)*100:.1f}%  p90 {np.percentile(rr,90)*100:.1f}%")
    print(f"per-head ||mean_V|| {np.round(np.linalg.norm(vm,axis=1),2)}  "
          f"V rms {np.sqrt((d.V**2).mean()):.3f}")

    # ---- K-only / V-only scalar, WHT, q4 ----
    print("\n-- scalar split (other tensor exact) --")
    for bits in (4, 3):
        for side in ("K", "V"):
            Khat = d.K.copy(); Vhat = d.V.copy()
            for h in range(NKV):
                if side == "K":
                    Khat[h], _ = quant_blockwise(d.K[h], bits, R)
                else:
                    Vhat[h], _ = quant_blockwise(d.V[h], bits, R)
            ev(d, outs, Khat, Vhat, f"{side} {bits}b wht", (16 * bits + 8) * 2)

    # ---- V mean removal ----
    print("\n-- V mean-removed scalar (K exact) --")
    for bits in (4, 3, 2):
        Vhat = np.empty_like(d.V)
        for h in range(NKV):
            res, _ = quant_blockwise(d.V[h] - vm[h], bits, None)
            Vhat[h] = res + vm[h]
        ev(d, outs, d.K, Vhat, f"V-mean {bits}b direct", (16 * bits + 8) * 2)

    # ---- PQ frontier, K only / V only, WHT space, centered ----
    print("\n-- PQ frontier (8 splits, centered, WHT space, other tensor exact) --")
    for side in ("K", "V"):
        X = d.K if side == "K" else d.V
        for bits in (2, 3, 4, 6, 8):
            ta = time.time()
            Xh = np.empty_like(X); mu = np.empty((NKV, D), np.float32)
            for h in range(NKV):
                mu[h] = X[h].mean(0)
                Xh[h] = (X[h] - mu[h]) @ R.T
            Khat = d.K.copy(); Vhat = d.V.copy()
            if side == "K":
                for h in range(NKV):
                    c = fit_pq(Xh[h], 8, bits, seed=bits)
                    Khat[h] = (pq_roundtrip(Xh[h], c) @ R) + mu[h]
            else:
                for h in range(NKV):
                    c = fit_pq(Xh[h], 8, bits, seed=bits)
                    Vhat[h] = (pq_roundtrip(Xh[h], c) @ R) + mu[h]
            print(f"  fit {side} {bits}b {time.time()-ta:.1f}s")
            ev(d, outs, Khat, Vhat, f"PQ{bits} {side} cwht", bits)

    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
