"""Selector evaluation: reproduce pq88w + tail, then plug in learned sketches.

Metric is the union-softmax output relerr over the 3 query heads of each KV head,
with the one-vector tail restoration from docs/refinekv-port.md:
  out = [sum_U w v + lam * e * (sum_v - sum_U v)]
      / [sum_U w     + lam * e * (cnt  - |U|)]
  e = exp(scale q.kbar + bias[1024] - m),  lam = 1.4
"""
import os, time, gc
import numpy as np
from common import Dump, relerr, report, fmt, OUT, NQ, NKV, NH, D, HEADS

os.makedirs(OUT, exist_ok=True)
LAM = 1.4


def whiten_basis(d, tlist, eps=1e-4):
    """Sigma_q per kv head -> (W=Sigma^1/2, Wi=Sigma^-1/2), symmetric."""
    sig = np.zeros((NKV, D, D), np.float64)
    for t in tlist:
        q = d.q[t].reshape(NKV, 3, D).astype(np.float64)
        for kv in range(NKV):
            sig[kv] += q[kv].T @ q[kv]
    sig /= (len(tlist) * 3)
    W = np.empty_like(sig); Wi = np.empty_like(sig)
    for kv in range(NKV):
        ev, V = np.linalg.eigh(sig[kv])
        ev = np.maximum(ev, ev.max() * eps)
        W[kv] = (V * np.sqrt(ev)) @ V.T
        Wi[kv] = (V / np.sqrt(ev)) @ V.T
    return W.astype(np.float32), Wi.astype(np.float32)


def kmeans(X, k, iters=20, seed=0, sample=16384):
    rng = np.random.default_rng(seed)
    if X.shape[0] > sample:
        X = X[rng.choice(X.shape[0], sample, replace=False)]
    X = np.ascontiguousarray(X, np.float32)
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


class PqSketch:
    def __init__(self, nsplit=8, bits=8):
        self.nsplit = nsplit
        self.bits = bits
        self.k = 1 << bits
        self.cent = None

    def fit(self, X, seed=0):
        n, d = X.shape
        dim = d // self.nsplit
        self.cent = np.stack([kmeans(X[:, s * dim:(s + 1) * dim], self.k, seed=seed + s)
                              for s in range(self.nsplit)])
        return self

    def encode(self, X, batch=16384):
        n, d = X.shape
        dim = d // self.nsplit
        Z = X.reshape(n, self.nsplit, dim)
        codes = np.empty((n, self.nsplit), np.uint8 if self.k <= 256 else np.uint16)
        for s in range(self.nsplit):
            c = self.cent[s]; c2 = (c * c).sum(1)
            for a in range(0, n, batch):
                z = Z[a:a + batch, s, :]
                codes[a:a + batch, s] = ((z * z).sum(1)[:, None] - 2.0 * (z @ c.T) + c2).argmin(1)
        return codes

    def bytes(self):
        return self.nsplit * self.bits / 8.0


def opq_fit(X, nsplit, bits, iters=8, seed=0, verbose=False):
    """Optimized product quantization: alternating k-means and orthogonal Procrustes."""
    n, d = X.shape
    R = np.eye(d, dtype=np.float32)
    sk = PqSketch(nsplit, bits)
    for it in range(iters):
        Y = X @ R.T
        sk.fit(Y, seed=seed + 100 * it)
        codes = sk.encode(Y)
        dim = d // nsplit
        Yhat = np.empty_like(Y)
        for s in range(nsplit):
            Yhat[:, s * dim:(s + 1) * dim] = sk.cent[s][codes[:, s]]
        M = Yhat.T.astype(np.float64) @ X.astype(np.float64)
        U, _, Vt = np.linalg.svd(M)
        R = (U @ Vt).astype(np.float32)
        err = np.linalg.norm(X @ R.T - Yhat) / np.linalg.norm(X)
        if verbose:
            print(f"    opq it{it} relerr {err:.4f}")
    return R, sk


def eval_pipeline(d, outs, score_fn, tag, fs, lam=LAM, tail=True, tlist=None, verbose=True):
    """One pass over t, exact S/W once, sketch scores once, then every f."""
    res = {f: dict(errs=[], unions=[]) for f in fs}
    for t in (tlist if tlist is not None else range(NQ)):
        n = int(d.valid[t]); idx = d.idx[t, :n]
        q = d.q[t].reshape(NKV, 3, D)
        S = np.empty((NKV, 3, n), np.float32)
        for kv in range(NKV):
            s = (d.K[kv, :n] @ q[kv].T) * d.scale
            s += d.bias[t][HEADS[kv]][:, idx].T
            S[kv] = s.T
        m = S.max(axis=2, keepdims=True)
        W = np.exp(S - m)
        sumv = d.V[:, :n].sum(1)          # [8,128]
        kbar = d.K[:, :n].mean(1)         # [8,128]
        SS = score_fn(t, n)               # [8,3,n]
        for f in fs:
            k = max(1, int(np.ceil(f * n)))
            for kv in range(NKV):
                U = np.zeros(n, bool)
                for j3 in range(3):
                    U[np.argpartition(-SS[kv, j3], k - 1)[:k]] = True
                idxU = np.flatnonzero(U)
                VU = np.asarray(d.V[kv, idxU, :])       # [|U|,128], compact copy
                res[f]["unions"].append(len(idxU) / n)
                for j3 in range(3):
                    w = W[kv, j3][idxU]
                    den = w.sum()
                    num = w @ VU
                    if tail:
                        e = np.exp(d.scale * (q[kv, j3] @ kbar[kv]) +
                                   d.bias[t, kv * 3 + j3, 1024] - m[kv, j3, 0])
                        num = num + lam * e * (sumv[kv] - VU.sum(0))
                        den = den + lam * e * (n - len(idxU))
                    res[f]["errs"].append(relerr(num / den, outs[t, kv, j3]))
    out = []
    for f in fs:
        e = np.asarray(res[f]["errs"])
        r = dict(f=f, mean=e.mean(), p90=np.percentile(e, 90), p99=np.percentile(e, 99),
                 worst=e.max(), union=np.mean(res[f]["unions"]), n=e.size)
        out.append(r)
        if verbose:
            print(f"{tag:<24s} f={f:.3f} mean {r['mean']*100:6.3f}% p90 {r['p90']*100:6.2f}% "
                  f"p99 {r['p99']*100:6.2f}% worst {r['worst']*100:6.2f}% union {r['union']*100:5.2f}%")
    return out


def make_pq_scorer(d, W, Wi, mu, sks, codes, rots=None):
    """LUT scorer. sks[kv], codes[kv], optional rots[kv] (query-side rotation)."""
    scale = d.scale
    lut_cache = {}

    def build_luts(t):
        key = t
        luts = []
        for kv in range(NKV):
            luts_kv = []
            for j3 in range(3):
                q = d.q[t, kv * 3 + j3, :]
                qt0 = Wi[kv] @ q
                qt = rots[kv] @ qt0 if rots is not None else qt0
                dim = D // sks[kv].nsplit
                lut = np.empty((sks[kv].nsplit, sks[kv].k), np.float32)
                for sp in range(sks[kv].nsplit):
                    lut[sp] = sks[kv].cent[sp] @ qt[sp * dim:(sp + 1) * dim]
                lut_extra = (W[kv] @ mu[kv]) @ qt0
                luts_kv.append((lut, lut_extra))
            luts.append(luts_kv)
        lut_cache[key] = luts
        return luts

    def fn(t, n):
        luts = lut_cache.get(t) or build_luts(t)
        out = np.empty((NKV, 3, n), np.float32)
        bias = d.bias[t]
        for kv in range(NKV):
            c = codes[kv]
            for j3 in range(3):
                lut, extra = luts[kv][j3]
                s = extra + np.zeros(n, np.float32)
                for sp in range(sks[kv].nsplit):
                    s += lut[sp][c[:n, sp]]
                out[kv, j3] = s * scale + bias[kv * 3 + j3][d.idx[t, :n]]
        return out
    return fn


def build_cached(d, fit_t, cache_name, nsplit=8, bits=8, rots=None, X=None, verbose=True):
    """Fit (or load) whiten + per-head PQ. Returns W, Wi, mu, sks, codes."""
    path = os.path.join(OUT, cache_name)
    if os.path.exists(path):
        z = np.load(path)
        W, Wi, mu = z["W"], z["Wi"], z["mu"]
        sks = []
        for kv in range(NKV):
            s = PqSketch(nsplit, bits)
            s.cent = z[f"cent{kv}"]
            sks.append(s)
        codes = {kv: z[f"codes{kv}"] for kv in range(NKV)}
        return W, Wi, mu, sks, codes
    W, Wi = whiten_basis(d, fit_t)
    mu = np.empty((NKV, D), np.float32)
    sks = []; codes = {}
    for kv in range(NKV):
        mu[kv] = d.K[kv].mean(0)
        Xw = (d.K[kv] - mu[kv]) @ W[kv].T
        if rots is not None:
            Xw = Xw @ rots[kv].T
        s = PqSketch(nsplit, bits).fit(Xw, seed=1 + kv)
        sks.append(s); codes[kv] = s.encode(Xw)
        if verbose:
            print(f"  kv{kv} fit")
        del Xw
        gc.collect()
    save = dict(W=W, Wi=Wi, mu=mu)
    for kv in range(NKV):
        save[f"cent{kv}"] = sks[kv].cent
        save[f"codes{kv}"] = codes[kv]
    np.savez_compressed(path, **save)
    return W, Wi, mu, sks, codes


def main():
    t0 = time.time()
    d = Dump(); z = np.load(os.path.join(OUT, "refs.npz")); outs = z["out"]
    print(f"loaded {time.time()-t0:.1f}s")

    fit_t = list(range(NQ)); eval_t = list(range(1, NQ, 2))
    W, Wi, mu, sks, codes = build_cached(d, fit_t, "pq88w-full.npz", 8, 8)
    print(f"pq88w ready {time.time()-t0:.1f}s")

    fn = make_pq_scorer(d, W, Wi, mu, sks, codes)
    r1 = eval_pipeline(d, outs, fn, "pq88w", fs=(0.05, 0.10), tail=False)
    r2 = eval_pipeline(d, outs, fn, "pq88w+tail", fs=(0.03, 0.04, 0.05, 0.06), tail=True)
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
