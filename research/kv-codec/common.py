"""Shared loader/evaluator for the trained KV codec experiments.

Everything is CPU-only, float32 numpy. The reference is the q4_0-decoded K/V in
the 128K dump, i.e. the same reference every attn-* analyzer uses.

Dump layout (results/raw/sparse-128k-final/dump):
  q.bin     f32 [24 heads][128 queries][128 dims]
  bias.bin  f32 [128 queries][24 heads][1025 buckets]
  index.bin i32 [128 queries][n_kv_tokens]   bucket = min(1024, n-1-j)
  mask.bin  f16 [128 queries][n_kv_tokens]   finite = key visible
  k.bin     q4_0 [n_kv_tokens][8 kv heads][72 B]
  v.bin     q4_0 [n_kv_tokens][8 kv heads][72 B]

K and V are stored head-major [8, ntok, 128] so every (query, head) slice is a
contiguous BLAS operand.
"""
import os
import numpy as np

NQ = 128
NH = 24
NKV = 8
D = 128
DUMP = os.path.join(os.path.dirname(__file__), "..", "..", "results", "raw",
                    "sparse-128k-final", "dump")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "raw", "kv-codec")
HEADS = np.arange(NH).reshape(NKV, 3)


def _read(path, dtype):
    return np.fromfile(path, dtype=dtype)


def deq_q4(raw):
    """raw: uint8 [n, 72] -> f32 [n, 128]."""
    n = raw.shape[0]
    b = raw.reshape(n, 4, 18)
    d = b[:, :, 0:2].copy().view(np.float16).astype(np.float32)  # [n,4,1]
    nib = b[:, :, 2:18]
    lo = (nib & 0x0F).astype(np.float32) - 8.0
    hi = (nib >> 4).astype(np.float32) - 8.0
    out = np.empty((n, 4, 32), np.float32)
    out[:, :, :16] = lo * d
    out[:, :, 16:] = hi * d
    return out.reshape(n, 128)


class Dump:
    def __init__(self, dump=DUMP, cache=True):
        self.path = dump
        self.q = _read(os.path.join(dump, "q.bin"), np.float32).reshape(NQ, NH, D)
        self.bias = _read(os.path.join(dump, "bias.bin"), np.float32).reshape(NQ, NH, 1025)
        self.idx = _read(os.path.join(dump, "index.bin"), np.int32).reshape(NQ, -1)
        self.mask = _read(os.path.join(dump, "mask.bin"), np.float16).reshape(NQ, -1)
        self.ntok = self.idx.shape[1]
        self.valid = np.array([np.isfinite(self.mask[t]).sum() for t in range(NQ)], np.int64)
        self.scale = 0.0883883461
        self.K = self._load_kv("k.bin", "k.f32.npy", cache)
        self.V = self._load_kv("v.bin", "v.f32.npy", cache)

    def _load_kv(self, name, cache_name, cache):
        cpath = os.path.join(OUT, "cache", cache_name)
        if cache and os.path.exists(cpath):
            return np.load(cpath, mmap_mode="r")
        raw = np.fromfile(os.path.join(self.path, name), np.uint8)
        raw = raw.reshape(self.ntok, NKV, 72)
        if not cache:
            out = np.empty((NKV, self.ntok, D), np.float32)
            for h in range(NKV):
                out[h] = deq_q4(raw[:, h, :])
            return out
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        arr = np.lib.format.open_memmap(cpath, mode="w+", dtype=np.float32,
                                        shape=(NKV, self.ntok, D))
        for h in range(NKV):
            arr[h] = deq_q4(raw[:, h, :])
        arr.flush()
        del arr, raw
        return np.load(cpath, mmap_mode="r")

    def refs(self, t):
        """Exact dense attention on the dump's q4 K/V for one query position.

        Returns scores [8,3,n], weights [8,3,n], out [8,3,128], n.
        """
        n = int(self.valid[t])
        idx = self.idx[t, :n]
        q = self.q[t].reshape(NKV, 3, D)
        S = np.empty((NKV, 3, n), np.float32)
        for kv in range(NKV):
            s = (self.K[kv, :n] @ q[kv].T) * self.scale
            s += self.bias[t][HEADS[kv]][:, idx].T
            S[kv] = s.T
        m = S.max(axis=2, keepdims=True)
        W = np.exp(S - m)
        W /= W.sum(axis=2, keepdims=True)
        out = np.empty((NKV, 3, D), np.float32)
        for kv in range(NKV):
            out[kv] = W[kv] @ self.V[kv, :n]
        return S, W, out, n

    def eval_head(self, out_ref, kv, Kh, Vh, tlist=None):
        """Output relerr for one KV head (Kh, Vh: [ntok,128])."""
        errs = []
        for t in (tlist if tlist is not None else range(NQ)):
            n = int(self.valid[t])
            idx = self.idx[t, :n]
            q = self.q[t].reshape(NKV, 3, D)[kv]
            s = (Kh[:n] @ q.T) * self.scale + self.bias[t][HEADS[kv]][:, idx].T
            s = np.where(np.isfinite(s), s, -1e30)
            s -= s.max(axis=0, keepdims=True)
            w = np.exp(s)
            w /= w.sum(axis=0, keepdims=True)
            errs.append(relerr(w.T @ Vh[:n], out_ref[t, kv]).ravel())
        return np.concatenate(errs)

    def eval_with(self, out_ref, Khat, Vhat, tlist=None):
        """Output relerr of a decoded (Khat, Vhat) pair on all queries."""
        errs = []
        for t in (tlist if tlist is not None else range(NQ)):
            n = int(self.valid[t])
            idx = self.idx[t, :n]
            q = self.q[t].reshape(NKV, 3, D)
            out = np.empty((NKV, 3, D), np.float32)
            for kv in range(NKV):
                s = (Khat[kv, :n] @ q[kv].T) * self.scale
                s += self.bias[t][HEADS[kv]][:, idx].T
                s = np.where(np.isfinite(s), s, -1e30)
                s -= s.max(axis=0, keepdims=True)
                w = np.exp(s)
                w /= w.sum(axis=0, keepdims=True)
                out[kv] = w.T @ Vhat[kv, :n]
            errs.append(relerr(out, out_ref[t]).ravel())
        return np.concatenate(errs)


def relerr(out, ref):
    num = ((out - ref) ** 2).sum(axis=-1)
    den = (ref ** 2).sum(axis=-1)
    return np.sqrt(num / np.maximum(den, 1e-30))


def report(errs, name=""):
    e = np.asarray(errs, np.float64)
    return dict(name=name, n=e.size, mean=e.mean(), p90=np.percentile(e, 90),
                p99=np.percentile(e, 99), worst=e.max())


def fmt(r):
    return (f"{r['name']:<28s} n={r['n']:5d} mean {r['mean']*100:7.3f}%  "
            f"p90 {r['p90']*100:7.3f}%  p99 {r['p99']*100:7.3f}%  worst {r['worst']*100:7.3f}%")
