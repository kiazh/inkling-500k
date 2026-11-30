"""OPQ test on one head: does a learned rotation beat plain PQ at equal bytes?"""
import os, time, gc
import numpy as np
from common import Dump, relerr, OUT, NQ, NKV, D
from selector import whiten_basis, PqSketch, kmeans, make_pq_scorer, eval_pipeline

os.makedirs(OUT, exist_ok=True)


def opq_fit(X, nsplit, bits, iters=6, seed=0, verbose=True):
    n, d = X.shape
    R = np.eye(d, dtype=np.float32)
    best = (1e9, R, None)
    hist = []
    for it in range(iters):
        Y = X @ R.T
        sk = PqSketch(nsplit, bits).fit(Y, seed=seed + 100 * it)
        codes = sk.encode(Y)
        dim = d // nsplit
        Yhat = np.empty_like(Y)
        for s in range(nsplit):
            Yhat[:, s * dim:(s + 1) * dim] = sk.cent[s][codes[:, s]]
        err = np.linalg.norm(Y - Yhat) / np.linalg.norm(X)
        hist.append(err)
        if err < best[0]:
            best = (err, R.copy(), sk)
        M = X.T.astype(np.float64) @ Yhat.astype(np.float64)
        U, _, Vt = np.linalg.svd(M)
        R = (Vt.T @ U.T).astype(np.float32)
        if verbose:
            print(f"    opq it{it} relerr {err:.4f}")
    # final refit with the best rotation
    err, Rb, skb = best
    Y = X @ Rb.T
    sk2 = PqSketch(nsplit, bits).fit(Y, seed=seed + 999)
    codes2 = sk2.encode(Y)
    Yhat2 = np.empty_like(Y)
    for s in range(nsplit):
        Yhat2[:, s * dim:(s + 1) * dim] = sk2.cent[s][codes2[:, s]]
    err2 = np.linalg.norm(Y - Yhat2) / np.linalg.norm(X)
    if err2 < err:
        return Rb, sk2, hist
    return Rb, skb, hist


def score_corr(d, W, Wi, mu, sk, codes, R, t, kv):
    n = int(d.valid[t])
    q = d.q[t].reshape(NKV, 3, D)
    se = (d.K[kv, :n] @ q[kv].T) * d.scale
    out = []
    for j3 in range(3):
        qt = Wi[kv] @ q[kv, j3]
        if R is not None:
            qt = R @ qt
        dim = D // sk.nsplit
        s = np.zeros(n, np.float32)
        for sp in range(sk.nsplit):
            s += sk.cent[sp][codes[:n, sp]] @ qt[sp * dim:(sp + 1) * dim]
        s *= d.scale
        k = int(0.10 * n)
        a = set(np.argpartition(-se[:, j3], k - 1)[:k])
        b = set(np.argpartition(-s, k - 1)[:k])
        out.append((np.corrcoef(se[:, j3], s)[0, 1], len(a & b) / k,
                    np.sqrt(((se[:, j3] - s) ** 2).mean()) / se[:, j3].std()))
    return out


def main():
    t0 = time.time()
    d = Dump(); z = np.load(os.path.join(OUT, "refs.npz")); outs = z["out"]
    W, Wi = whiten_basis(d, list(range(NQ)))
    kv = 0
    mu = d.K[kv].mean(0)
    Xw = (d.K[kv] - mu) @ W[kv].T
    rng = np.random.default_rng(0)
    samp = Xw[rng.choice(Xw.shape[0], 32768, replace=False)]
    print(f"data {time.time()-t0:.1f}s")

    for nsplit, bits in ((8, 8), (16, 6)):
        print(f"\n== {nsplit}x{bits} ({nsplit*bits/8:.0f} B) ==")
        t = time.time()
        R, sk, hist = opq_fit(samp, nsplit, bits, iters=5, seed=1)
        print(f"  opq {time.time()-t:.1f}s")
        codes_s = sk.encode(samp)
        print(f"  sample recon {np.linalg.norm(samp - sk.cent[np.arange(nsplit)[None,:], codes_s].reshape(-1,128))/np.linalg.norm(samp):.4f}")
        # encode all keys and compare score quality
        Yall = Xw @ R.T
        codes = sk.encode(Yall)
        for tt in (0, 1, 2):
            r = score_corr(d, W, Wi, mu, sk, codes, R, tt, kv)
            print(f"  t{tt} " + "  ".join(f"corr {a:.3f} rec {b:.3f} rmse {c:.2f}" for a, b, c in r))
        # plain PQ at the same rate
        skp = PqSketch(nsplit, bits).fit(Xw, seed=1)
        cp = skp.encode(Xw)
        for tt in (0, 1, 2):
            r = score_corr(d, W, Wi, mu, skp, cp, None, tt, kv)
            print(f"  pq t{tt} " + "  ".join(f"corr {a:.3f} rec {b:.3f} rmse {c:.2f}" for a, b, c in r))
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
