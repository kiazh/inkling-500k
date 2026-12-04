#!/usr/bin/env python
"""Per-KV-head K writer map P for a 2-bit K cache at ~32 B/key (CPU, numpy only).

Instrument: results/raw/kv16-16k/dump (layer 5, 96 query tokens, 16160 keys,
8 KV heads x 3 query heads x 128 dims, f16 K/V, kq_scale 0.0883883461).

Contract under test (writer map):
    K' = P K,      q' = P^-T q      =>  q' . K' = q . K  exactly,
so the dense scores survive any invertible P; only the 2-bit code on K' is lossy.
At read time P^-T (and the decoder A^T) fold into W_q, so they cost no bytes.
The metric is oscar_probe's: per (token, query head) rel_err = ||out-dense|| /
||dense||, mean/p90/p99/worst, plus cos.

Arms
  controls       K q4 blk32 (72 B, 4.338%), K q2 blk32 (40 B), per-channel q2/q3/q4
  maps (2 bit)   identity, WHT, K-PCA, whitening (S_k^-1/2), whitening+WHT,
                 OSCAR (q-covariance rotation, the existing probe), metric
                 (eigenbasis of the softmax-sensitivity query covariance -- the
                 "learned" writer map the brief asks for), GOR (Jacobi-optimal
                 rotation for sum_d (P S_k P^T)_dd (P M P^-1)_dd)
  allocation     metric/GOR basis with per-channel bits by greedy reverse
                 water-filling on the measured per-channel Lloyd MSE x metric
  decoder        per-KV-head 128x128 covariance decoder (aggregate softmax
                 metric, closed form) and the exact attention-output decoder
                 (CG on the 288 query rows, ridge-anchored to the per-key fit)

Byte convention (per key per head): codes = sum(bits)/8, plus the per-channel
codebook amortised over the cache.  K q4 blk32 = 18 B x 4 blocks = 72 B.

Usage:
  python scripts/kwriter_probe.py --stage arms
  python scripts/kwriter_probe.py --stage varm
  python scripts/kwriter_probe.py --stage joint
  python scripts/kwriter_probe.py --stage dec
"""
import argparse
import gc
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oscar_probe import (load_dump, attn_pass, q_blk32, wht_R, pca_R,
                         NQ, NH, NKV, oscar_R, sqrtm_psd)  # noqa: E402

DUMP = "results/raw/kv16-16k/dump"
OUT = "results/raw/kwriter"


# ------------------------------------------------------------------ lean utils
def fit_lev(X, nlev, iters=8, sub=4, batch=256):
    """Per-channel Lloyd-Max, float32, small batches (16 GB box, other jobs)."""
    Xs = X[::sub]
    qs = (np.arange(nlev) + 0.5) / nlev
    L = np.quantile(Xs, qs, axis=0).T.astype(np.float32).copy()
    for _ in range(iters):
        k = np.empty(Xs.shape, np.int16)
        for i in range(0, Xs.shape[0], batch):
            d = np.abs(Xs[i:i + batch, :, None] - L[None, :, :])
            k[i:i + batch] = d.argmin(2)
        for c in range(nlev):
            m = k == c
            cnt = m.sum(0)
            s = (Xs * m).sum(0)
            L[:, c] = np.where(cnt > 0, s / np.maximum(cnt, 1), L[:, c])
    L.sort(1)
    return L


def code_of(X, L, batch=512):
    out = np.empty(X.shape, np.int16)
    for i in range(0, X.shape[0], batch):
        out[i:i + batch] = np.abs(X[i:i + batch, :, None] - L[None, :, :]).argmin(2)
    return out


def u_of(c, L):
    return L[np.arange(L.shape[0])[None, :], c]


def pct(e):
    s = np.sort(np.asarray(e).ravel())
    n = len(s)
    return dict(mean=100.0 * float(s.mean()),
                p90=100.0 * float(s[int(np.round((n - 1) * 0.90))]),
                p99=100.0 * float(s[int(np.round((n - 1) * 0.99))]),
                worst=100.0 * float(s[-1]))


# ----------------------------------------------------------------------- engine
class Probe:
    def __init__(self, dump):
        d = load_dump(dump)
        self.K = [d["K"][h].astype(np.float32) for h in range(NKV)]
        self.V = [d["V"][h].astype(np.float32) for h in range(NKV)]
        self.Q = d["Q"].astype(np.float32)
        self.BIAS = d["BIAS"].astype(np.float32)
        self.MASK = d["MASK"]
        self.IDX = d["IDX"]
        self.scale = np.float32(d["scale"])
        self.nt, self.nmax = self.Q.shape[0], self.K[0].shape[0]
        self.neg = np.where(self.MASK, 0.0, -np.inf).astype(np.float32)
        self.dense = self.attn(self.K, self.V)
        self.dnrm = np.linalg.norm(self.dense, axis=2)

    def attn(self, Kl, Vl):
        out = np.empty((self.nt, NH, NQ), np.float32)
        for kv in range(NKV):
            for j3 in range(3):
                h = kv * 3 + j3
                s = self.scale * (self.Q[:, h, :] @ Kl[kv].T)
                s += np.take_along_axis(self.BIAS[:, h, :], self.IDX, axis=1) + self.neg
                s -= s.max(1, keepdims=True)
                w = np.exp(s)
                w /= w.sum(1, keepdims=True)
                out[:, h, :] = w @ Vl[kv]
        return out

    def err(self, Kl, Vl=None):
        o = self.attn(Kl, self.V if Vl is None else Vl)
        diff = o - self.dense
        err = np.sqrt((diff * diff).sum(-1) / np.maximum((self.dense ** 2).sum(-1), 1e-300))
        cos = (o * self.dense).sum(-1) / np.maximum(
            np.linalg.norm(o, axis=-1) * self.dnrm, 1e-300)
        return err, cos

    def weights_h(self, kv):
        W = np.empty((self.nt, 3, self.nmax), np.float32)
        for j3 in range(3):
            h = kv * 3 + j3
            s = self.scale * (self.Q[:, h, :] @ self.K[kv].T)
            s += np.take_along_axis(self.BIAS[:, h, :], self.IDX, axis=1) + self.neg
            s -= s.max(1, keepdims=True)
            w = np.exp(s)
            w /= w.sum(1, keepdims=True)
            W[:, j3, :] = w
        return W

    def metric(self, kv, W, tok=None):
        """M = sum_r alpha_r q_r q_r^T, alpha_r = sum_j (w_rj ||V_j-o_r||/||o_r||)^2:
        the first-order variance of the attention output caused by score errors."""
        M = np.zeros((NQ, NQ))
        Vh = self.V[kv].astype(np.float64)
        Vj2 = (Vh ** 2).sum(1)
        sel = np.ones(self.nt, bool) if tok is None else tok
        for j3 in range(3):
            h = kv * 3 + j3
            w = W[sel, j3, :].astype(np.float64)
            q = self.Q[sel, h, :].astype(np.float64)
            o = self.dense[sel, h, :].astype(np.float64)
            nrm2 = (o * o).sum(1)
            d2 = Vj2[:, None] - 2 * (Vh @ o.T) + nrm2[None, :]
            alpha = ((w * w) * d2.T / nrm2[:, None]).sum(1)
            M += (q * alpha[:, None]).T @ q
        return M / np.trace(M)

    def gauss_rot(self, A, B, sweeps=2, nang=24):
        """min over orthogonal R of sum_d (R A R^T)_dd (R B R^T)_dd.
        Jacobi plane-rotation coordinate search; returns R, f."""
        n = A.shape[0]
        A = A.copy()
        B = B.copy()
        R = np.eye(n)
        th = np.linspace(-np.pi / 4, np.pi / 4, nang)
        C_, S_ = np.cos(th), np.sin(th)
        for _ in range(sweeps):
            gain = 0.0
            for i in range(n - 1):
                for j in range(i + 1, n):
                    aii, ajj, aij = A[i, i], A[j, j], A[i, j]
                    bii, bjj, bij = B[i, i], B[j, j], B[i, j]
                    ni = C_ * C_ * aii + 2 * C_ * S_ * aij + S_ * S_ * ajj
                    nj = S_ * S_ * aii - 2 * C_ * S_ * aij + C_ * C_ * ajj
                    mi = C_ * C_ * bii + 2 * C_ * S_ * bij + S_ * S_ * bjj
                    mj = S_ * S_ * bii - 2 * C_ * S_ * bij + C_ * C_ * bjj
                    f = ni * mi + nj * mj
                    k = int(np.argmin(f))
                    if f[k] < aii * bii + ajj * bjj - 1e-15:
                        c, s = C_[k], S_[k]
                        G = np.eye(n)
                        G[i, i] = c
                        G[j, j] = c
                        G[i, j] = s
                        G[j, i] = -s
                        A = G @ A @ G.T
                        B = G @ B @ G.T
                        R = G @ R
                        gain += aii * bii + ajj * bjj - f[k]
            if gain < 1e-12:
                break
        return R, float(np.sum(np.diag(A) * np.diag(B)))



# ---------------------------------------------------------------- SRFT arm
def srft_R(seed, n=NQ):
    """Real orthonormal SRFT: D1 * H[perm] * D2 (signed/permuted Hadamard)."""
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    H = (H / np.sqrt(n)).astype(np.float32)
    rng = np.random.default_rng(seed)
    d1 = rng.choice(np.array([-1.0, 1.0], np.float32), n)
    d2 = rng.choice(np.array([-1.0, 1.0], np.float32), n)
    perm = rng.permutation(n)
    return (d1[:, None] * H[perm, :] * d2[None, :]).astype(np.float32)


def srft_levels(nbits):
    """Fixed unit-variance Gaussian Lloyd-Max codebook (calibration-free)."""
    rng = np.random.default_rng(4242 + nbits)
    x = rng.standard_normal((200000, 1)).astype(np.float32)
    return fit_lev(x, 1 << nbits, iters=25).ravel().astype(np.float32)


def srft_quant(Y, R, bits, levels):
    """Y = P K; per-key RMS norm; fixed per-coordinate levels; back to K."""
    n = np.sqrt((Y.astype(np.float64) ** 2).mean(1))
    nf = n.astype(np.float16).astype(np.float32)
    U = Y / np.maximum(nf, 1e-30)[:, None]
    Uh = np.empty_like(U)
    for d, b in enumerate(bits):
        L = levels[int(b)]
        idx = np.abs(U[:, d, None] - L[None, :]).argmin(1)
        Uh[:, d] = L[idx]
    Yh = Uh * nf[:, None]
    return (Yh @ R).astype(np.float32), nf


def srft_report(tag, out, kb, even, odd, t0):
    e, c = out
    so = pct(e[odd].ravel())
    se = pct(e[even].ravel())
    print(f"  {tag:<36} odd {so['mean']:7.3f}%  p99 {so['p99']:6.2f}  worst {so['worst']:6.2f}  "
          f"even {se['mean']:6.3f}%  cos {np.mean(c[odd]):.6f}  {kb:6.2f} B  [{time.time()-t0:.0f}s]",
          flush=True)
    return so



def viterbi_tcq(x, L):
    """4-state rate-1/2 TCQ, 16 interleaved levels; x (N,T), L (T,16)."""
    N, T = x.shape
    dp = np.full((N, 4), np.inf, np.float32)
    dp[:, 0] = 0.0
    choice = np.zeros((T, N, 4, 2), np.int8)
    for ti in range(T):
        Lg = L[ti].reshape(4, 4).T          # group s = levels s, s+4, s+8, s+12
        cost = (x[:, ti, None, None] - Lg[None, :, :]) ** 2
        cand = dp[:, :, None] + cost
        ndp = np.full((N, 4), np.inf, np.float32)
        for s in range(4):
            for c in range(4):
                ns = (s + c) & 3
                v = cand[:, s, c]
                m = v < ndp[:, ns]
                ndp[m, ns] = v[m]
                choice[ti, m, ns, 0] = s
                choice[ti, m, ns, 1] = c
        dp = ndp
    s = np.argmin(dp, axis=1)
    codes = np.zeros((N, T), np.int8)
    for ti in range(T - 1, -1, -1):
        s0 = choice[ti, np.arange(N), s, 0]
        c = choice[ti, np.arange(N), s, 1]
        codes[:, ti] = c
        s = s0
    st = np.zeros(N, np.int8)
    xh = np.empty_like(x)
    for ti in range(T):
        Lg = L[ti].reshape(4, 4).T
        c = codes[:, ti].astype(np.int64)
        xh[:, ti] = Lg[st.astype(np.int64), c]
        st = ((st + c) & 3).astype(np.int8)
    return xh, codes


def tcq_quant(Y, R, bits, even):
    """TCQ on the 2-bit coords, scalar 8-level on the 3-bit coords."""
    N = Y.shape[0]
    n = np.sqrt((Y.astype(np.float64) ** 2).mean(1))
    nf = n.astype(np.float16).astype(np.float32)
    U = Y / np.maximum(nf, 1e-30)[:, None]
    d2 = [d for d, b in enumerate(bits) if b == 2]
    d3 = [d for d, b in enumerate(bits) if b == 3]
    Uhat = np.empty_like(U)
    if d2:
        L2 = np.stack([fit_lev(U[even, d, None], 16, iters=20).ravel()
                       for d in d2]).astype(np.float32)
        xh, _ = viterbi_tcq(U[:, d2], L2)
        Uhat[:, d2] = xh
    for d in d3:
        L8 = fit_lev(U[even, d, None], 8, iters=20).ravel().astype(np.float32)
        idx = np.abs(U[:, d, None] - L8[None, :]).argmin(1)
        Uhat[:, d] = L8[idx]
    Yh = Uhat * nf[:, None]
    return (Yh @ R).astype(np.float32), nf


# ------------------------------------------------------------------------ arms
def q_arm(P, Kl, nbits=2, table_b=8.0, nmax=16160):
    """Per-channel uniform-bits arm.  P: (128,128) map; stored tensor Y = P K,
    reconstructed as Yhat P^-1 (equal to folding P^-T into q)."""
    out = []
    for h in range(NKV):
        Y = Kl[h] @ P[h].T
        L = fit_lev(Y, 1 << nbits)
        out.append((u_of(code_of(Y, L), L) @ np.linalg.inv(P[h]).T).astype(np.float32))
        del Y, L
    return out


def alloc_arm(pr, maps, Ms, Btot, h_bits_out=None, tbytes_out=None):
    """Per-channel bits by greedy reverse water-filling on measured MSE x metric."""
    out = []
    for h in range(NKV):
        P = maps[h]
        Pi = np.linalg.inv(P).T
        Y = pr.K[h] @ P.T
        mse, UU = {}, {}
        for b in range(0, 6):
            if b == 0:
                mse[0] = Y.var(0).astype(np.float64)
                UU[0] = np.broadcast_to(Y.mean(0), Y.shape).copy()
            else:
                L = fit_lev(Y, 1 << b, iters=6 if b > 3 else 8)
                UU[b] = u_of(code_of(Y, L), L)
                mse[b] = ((Y - UU[b]) ** 2).mean(0).astype(np.float64)
                del L
        lam = np.diag(P.astype(np.float64) @ Ms[h] @ P.astype(np.float64).T)
        bd = np.zeros(NQ, int)
        cur = mse[0].copy()
        while bd.sum() < Btot:
            gain = np.array([(cur[d] - mse[min(bd[d] + 1, 5)][d]) * lam[d]
                             for d in range(NQ)])
            d = int(np.argmax(gain))
            if gain[d] <= 1e-15:
                break
            cur[d] = mse[bd[d] + 1][d]
            bd[d] += 1
        Uc = np.empty_like(Y)
        for b in np.unique(bd):
            Uc[:, bd == b] = UU[b][:, bd == b]
        out.append((Uc @ Pi).astype(np.float32))
        if h_bits_out is not None:
            h_bits_out.append(np.bincount(bd, minlength=6))
        if tbytes_out is not None:
            tbytes_out.append(float((2.0 * (1 << bd)).sum() / pr.nmax))
        del Y, mse, UU, Uc
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=DUMP)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--stage", default="arms")
    ap.add_argument("--arm", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    pr = Probe(args.dump)
    print(f"dump il=5 nt={pr.nt} keys={pr.nmax} scale={float(pr.scale):.10f} "
          f"rms|out| {np.sqrt((pr.dense ** 2).mean()):.4f}  [{time.time()-t0:.1f}s]",
          flush=True)


    if args.arm == "srft":
        even = (np.arange(pr.nt) % 2) == 0
        odd = ~even
        keven = (np.arange(pr.nmax) % 2) == 0
        lv2 = srft_levels(2)
        lv3 = srft_levels(3)
        levels = {2: lv2, 3: lv3}
        bitsK = np.array([3 if (d % 8) == 0 else 2 for d in range(NQ)], np.int8)
        bitsV = np.full(NQ, 2, np.int8)
        Rk = [srft_R(1000 + h) for h in range(NKV)]
        Rv = [srft_R(2000 + h) for h in range(NKV)]
        print("\n== SRFT arm (calibration-free fixed Gaussian Lloyd) ==", flush=True)
        print("  K bits 2.125 (16x3 + 112x2 = 34 B) + 2 B norm; V 2.000 (32 B) + 2 B norm; joint 70 B",
              flush=True)
        print("  levels 2-bit", np.round(lv2, 4).tolist(), " 3-bit", np.round(lv3, 4).tolist(), flush=True)

        Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Kq4e = pr.err(Kq4)
        srft_report("q4 blk32 K control (72 B)", Kq4e, 72.0, even, odd, t0)

        Ks = []
        for h in range(NKV):
            Y = pr.K[h] @ Rk[h].T
            Khat, _ = srft_quant(Y, Rk[h], bitsK, levels)
            Ks.append(Khat)
            del Y
        Ks_e = pr.err(Ks)
        so = srft_report("SRFT K-only (34+2 B)", Ks_e, 36.0, even, odd, t0)

        Vs = []
        for h in range(NKV):
            Y = pr.V[h] @ Rv[h].T
            Vhat, _ = srft_quant(Y, Rv[h], bitsV, levels)
            Vs.append(Vhat)
            del Y
        Vs_e = pr.err(Ks, Vs)
        sj = srft_report("SRFT K + SRFT V (70 B)", Vs_e, 70.0, even, odd, t0)


        # ---- TCQ: 4-state rate-1/2, 16 interleaved levels, per-channel even-fit
        v40_path = os.path.join(args.out, "v25_33233222.npz")
        V40l = None
        if os.path.exists(v40_path):
            _v40 = np.load(v40_path)["V"].astype(np.float32)
            if _v40.shape[0] != NKV:
                _v40 = _v40.reshape(NKV, -1, NQ)
            V40l = [_v40[h] for h in range(NKV)]
        Kt = []
        for h in range(NKV):
            Y = pr.K[h] @ Rk[h].T
            Khat, _ = tcq_quant(Y, Rk[h], bitsK, keven)
            Kt.append(Khat)
            del Y
        Kt_e = pr.err(Kt)
        sto = srft_report("TCQ K-only (34+2 B)", Kt_e, 36.0, even, odd, t0)

        Vt = []
        for h in range(NKV):
            Y = pr.V[h] @ Rv[h].T
            Vhat, _ = tcq_quant(Y, Rv[h], bitsV, keven)
            Vt.append(Vhat)
            del Y
        Vt_e = pr.err(Kt, Vt)
        stj = srft_report("TCQ K + TCQ V (70 B)", Vt_e, 70.0, even, odd, t0)

        if os.path.exists(v40_path):
            V40_e = pr.err(Kt, V40l)
            srft_report("TCQ K + V40 (76 B)", V40_e, 36.0 + 40.063, even, odd, t0)

        print("\n  TCQ gate K-only: mean<=4.338 p99<=12.46 worst<=42.99 -> "
              f"{'PASS' if (sto['mean']<=4.338 and sto['p99']<=12.46 and sto['worst']<=42.99) else 'FAIL'}",
              flush=True)
        print("  TCQ gate joint 70 B: mean<=6.179 p99<=21.20 worst<=41.74 -> "
              f"{'PASS' if (stj['mean']<=6.179 and stj['p99']<=21.20 and stj['worst']<=41.74) else 'FAIL'}",
              flush=True)
        print("  57 B K9 reference: K-only 3.484/17.00/27.40; 97 B joint 5.501/20.36/27.34 [M, k9_pack]",
              flush=True)

        Vq4 = [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Vq4_e = pr.err(Ks, Vq4)
        srft_report("SRFT K + q4 V (108 B)", Vq4_e, 108.0, even, odd, t0)

        v40_path = os.path.join(args.out, "v25_33233222.npz")
        if os.path.exists(v40_path):
            V40 = np.load(v40_path)["V"].astype(np.float32)
            if V40.shape[0] != NKV:
                V40 = V40.reshape(NKV, -1, NQ)
            V40l = [V40[h] for h in range(NKV)]
            V40_e = pr.err(Ks, V40l)
            srft_report("SRFT K + V40 33233222 (76 B)", V40_e, 36.0 + 40.063, even, odd, t0)
        else:
            print("  V40 file missing:", v40_path, flush=True)

        # reproduce the standing 112 B control: K q4 + V40
        if os.path.exists(v40_path):
            ctrl_e = pr.err(Kq4, V40l)
            srft_report("K q4 + V40 control (112 B)", ctrl_e, 112.063, even, odd, t0)

        print("\n  gate K-only: mean<=4.338 p99<=12.46 worst<=42.99 -> "
              f"{'PASS' if (so['mean']<=4.338 and so['p99']<=12.46 and so['worst']<=42.99) else 'FAIL'}",
              flush=True)
        print("  gate joint: mean<=6.179 p99<=21.20 worst<=41.74 -> "
              f"{'PASS' if (sj['mean']<=6.179 and sj['p99']<=21.20 and sj['worst']<=41.74) else 'FAIL'}",
              flush=True)
        return 0

    if args.stage == "diag":
        # per-head softmax concentration + where the K error lives
        print("\n== diag ==")
        for kv in range(NKV):
            M = pr.metric(kv, pr.weights_h(kv))
            lam = np.sort(np.linalg.eigvalsh(M))[::-1]
            print(f"  kv{kv}: metric share top1 {lam[0]:.3f} top8 {lam[:8].sum():.3f} "
                  f"top32 {lam[:32].sum():.3f} top64 {lam[:64].sum():.3f}")
        neff = np.empty((pr.nt, NH), np.float32)
        wtop = np.empty((pr.nt, NH, 4), np.float32)
        for kv in range(NKV):
            W = pr.weights_h(kv)
            for j3 in range(3):
                h = kv * 3 + j3
                w = W[:, j3, :]
                neff[:, h] = 1.0 / (w * w).sum(1)
                ws = np.sort(w, axis=1)[:, ::-1]
                wtop[:, h, 0] = ws[:, 0]
                wtop[:, h, 1] = ws[:, :4].sum(1)
                wtop[:, h, 2] = ws[:, :16].sum(1)
                wtop[:, h, 3] = ws[:, :64].sum(1)
        print("  neff pct 5/25/50/75/95:", np.percentile(neff, [5, 25, 50, 75, 95]).round(1))
        print("  w top1/top4/top16/top64 mean:", wtop.mean((0, 1)).round(3))
        Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Kq2 = [q_blk32(pr.K[h].astype(np.float64), 2).astype(np.float32) for h in range(NKV)]
        Knat = []
        for h in range(NKV):
            L = fit_lev(pr.K[h], 4)
            Knat.append(u_of(code_of(pr.K[h], L), L))
        e4 = pr.err(Kq4)[0]
        e2 = pr.err(Kq2)[0]
        en = pr.err(Knat)[0]
        print("  per-head q4:", " ".join(f"{pct(e4[:, 3*h:3*h+3])['mean']:5.2f}" for h in range(NKV)))
        print("  per-head q2blk:", " ".join(f"{pct(e2[:, 3*h:3*h+3])['mean']:5.2f}" for h in range(NKV)))
        print("  per-head q2chan:", " ".join(f"{pct(en[:, 3*h:3*h+3])['mean']:5.2f}" for h in range(NKV)))
        x = neff.ravel()
        qs = np.percentile(x, [0, 20, 40, 60, 80, 100])
        for nm, y in (("q4", e4.ravel()), ("q2blk", e2.ravel()), ("q2chan", en.ravel())):
            by = [100 * y[(x >= lo) & (x < hi)].mean() for lo, hi in zip(qs[:-1], qs[1:])]
            print(f"  {nm:6} err by neff quintile: " + " ".join(f"{v:6.2f}" for v in by)
                  + f"   corr {np.corrcoef(x, y)[0,1]:.3f}")
        idx = np.dstack(np.unravel_index(np.argsort(-en.ravel())[:8], en.shape))[0]
        print("  worst rows q2chan (t,h,err%,q4%,neff):",
              [(int(t), int(h), round(100 * float(en[t, h]), 1),
                round(100 * float(e4[t, h]), 1), round(float(neff[t, h]), 1)) for t, h in idx])
        return 0

    if args.stage == "arms":
        rows = []
        def rec(label, family, kb, out, note=""):
            e, c = out
            s = pct(e)
            r = dict(label=label, family=family, k_bytes=kb, mean=s["mean"],
                     cos=float(np.mean(c)), p90=s["p90"], p99=s["p99"],
                     worst=s["worst"],
                     head_mean=json.dumps([round(pct(e[:, 3*h:3*h+3])["mean"], 2)
                                           for h in range(NKV)]), note=note)
            rows.append(r)
            print(f"  {label:<40} {s['mean']:7.3f}%  cos {r['cos']:.6f}  "
                  f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
                  f"{kb:5.2f} B  [{time.time()-t0:.0f}s]", flush=True)
            return r

        print("\n== A. controls (V exact) ==")
        Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Kq2 = [q_blk32(pr.K[h].astype(np.float64), 2).astype(np.float32) for h in range(NKV)]
        rec("K q4 blk32 (engine)", "control", 72.0, pr.err(Kq4), "must reproduce 4.338")
        rec("K q2 blk32 (engine)", "control", 40.0, pr.err(Kq2), "must reproduce 16.960")
        del Kq2
        for b in (2, 3, 4):
            Kl = []
            for h in range(NKV):
                L = fit_lev(pr.K[h], 1 << b)
                Kl.append(u_of(code_of(pr.K[h], L), L))
                del L
            rec(f"K per-channel q{b} native", "control", NQ * b / 8.0,
                pr.err(Kl), "Lloyd per channel, no rotation")
            if b == 2:
                np.savez(os.path.join(args.out, "k_native_q2.npz"),
                         K=np.stack(Kl).astype(np.float16))
            del Kl

        # bases
        print("\n== B. 2-bit maps (uniform 2 bit/channel, 32.06 B) ==")
        maps = {}
        maps["identity"] = [np.eye(NQ, dtype=np.float32)] * NKV
        maps["WHT"] = [wht_R(h + 1).astype(np.float32) for h in range(NKV)]
        maps["K-PCA"] = [pca_R(pr.K[h])[0].astype(np.float32) for h in range(NKV)]
        # whitening (symmetric inverse sqrt of the centred covariance)
        Wm = []
        for h in range(NKV):
            X = pr.K[h].astype(np.float64)
            Xc = X - X.mean(0)
            C = (Xc.T @ Xc) / X.shape[0]
            w, U = np.linalg.eigh(0.5 * (C + C.T))
            w = np.clip(w, w.max() * 1e-6, None)
            Wm.append(((U * (1 / np.sqrt(w))) @ U.T).astype(np.float32))
        maps["whitening"] = Wm
        maps["whitening+WHT"] = [Wm[h] @ maps["WHT"][h] for h in range(NKV)]
        del Wm
        maps["OSCAR"] = [oscar_R(pr.Q[:, 3 * h:3 * h + 3, :].reshape(-1, NQ).astype(np.float64),
                                 pr.K[h].astype(np.float64))[0].astype(np.float32)
                         for h in range(NKV)]
        # learned: eigenbasis of the softmax-sensitivity metric
        Ms, Rmet, Rgor, fg = {}, {}, {}, []
        for h in range(NKV):
            Wh = pr.weights_h(h)
            M = pr.metric(h, Wh)
            Ms[h] = M
            lam, U = np.linalg.eigh(0.5 * (M + M.T))
            Rmet[h] = U.T.astype(np.float32)
            X = pr.K[h].astype(np.float64)
            Xc = X - X.mean(0)
            C = (Xc.T @ Xc) / X.shape[0]
            A0 = Rmet[h].astype(np.float64) @ C @ Rmet[h].astype(np.float64).T
            B0 = Rmet[h].astype(np.float64) @ M @ Rmet[h].astype(np.float64).T
            f0 = float(np.sum(np.diag(A0) * np.diag(B0)))
            R1, f1 = pr.gauss_rot(A0, B0, 2)
            Rgor[h] = (R1 @ Rmet[h].astype(np.float64)).astype(np.float32)
            fg.append((f0, f1))
            del Wh, X, C
        maps["M-eig (learned)"] = Rmet
        maps["GOR (learned rot)"] = Rgor
        print("  GOR Gaussian gain per head f0/f1:",
              " ".join(f"{a/b:.2f}" for a, b in fg), flush=True)

        arms = {}
        for name, Pm in maps.items():
            Kl = q_arm(Pm, pr.K)
            rec(f"K q2 {name}", "map", NQ * 2 / 8.0 + 0.06, pr.err(Kl))
            if name in ("identity", "WHT", "M-eig (learned)", "GOR (learned rot)"):
                np.savez(os.path.join(args.out, f"k_{name.replace(' ', '_').replace('(', '').replace(')', '')}_q2.npz"),
                         K=np.stack(Kl).astype(np.float16))
            del Kl
            gc.collect()

        # distribution of the learned map can be worse with uniform bits; show bytes 40 B too
        Kl = q_arm(maps["WHT"], pr.K, nbits=3)
        rec("K q3 WHT (48 B reference)", "map", 48.06, pr.err(Kl))
        del Kl

        print("\n== C. per-channel bit allocation (same 128x128 map, variable bits) ==")
        for nm in ("M-eig (learned)", "GOR (learned rot)"):
            for Btot in (224, 256, 288):
                bits = []
                Kl = alloc_arm(pr, maps[nm], Ms, Btot, bits)
                b = np.mean(bits, 0)
                rec(f"K alloc {Btot//8}B {nm}", "alloc", Btot / 8.0 + 0.3,
                    pr.err(Kl), "avg alloc " + "/".join(f"{x:.1f}" for x in b[1:]))
                if nm == "M-eig (learned)" and Btot == 256:
                    np.savez(os.path.join(args.out, "k_meig_alloc256.npz"),
                             K=np.stack(Kl).astype(np.float16))
                del Kl
                del b

        csv = os.path.join(args.out, "kwriter.csv")
        with open(csv, "w") as fh:
            fh.write("label,family,k_bytes,mean,cos,p90,p99,worst,head_mean,note\n")
            for r in rows:
                fh.write("{},{},{:.3f},{:.5f},{:.7f},{:.5f},{:.5f},{:.5f},{},{}\n".format(
                    r["label"], r["family"], r["k_bytes"], r["mean"], r["cos"],
                    r["p90"], r["p99"], r["worst"],
                    r["head_mean"].replace(",", ";"), r["note"].replace(",", ";")))
        print(f"\nwrote {csv}  [{time.time()-t0:.0f}s]")
        return 0

    if args.stage == "varm":
        # V 2-bit writer arm: WHT, per-channel Lloyd, w1 per-key weighted
        # output-anchored decoder + lattice encoder (the 32.06 B arm of vwriter).
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from vwriter_probe import (pack, rows_of, key_weights, fit_dec_key,
                                   fit_dec_anchor, vhat_of, encode_cd, norm_levels,
                                   err_vhat)
        even = (np.arange(pr.nt) % 2) == 0
        rm_even = rows_of(even)

        def fit_dec_mix(U, V, Wq, O, nrm, lam):
            """min_A ||V - [1,U]A||^2 + lam ||(O - Wq [1,U]A)/nrm||^2  (dec-mix)."""
            X = np.concatenate([np.ones((U.shape[0], 1)), U], 1)
            H = Wq @ X
            Hw = H / nrm[:, None]
            LHS = X.T @ X + lam * (Hw.T @ Hw)
            RHS = X.T @ V + lam * (Hw.T @ (O / nrm[:, None]))
            return np.linalg.solve(LHS, RHS)

        for mode, lam in (("anchor", 0.0),):
            Vs = []
            for h in range(NKV):
                V = pr.V[h].astype(np.float64)
                Wq = pr.weights_h(h).transpose(1, 0, 2).reshape(3 * pr.nt, pr.nmax)
                O = Wq @ V
                nrm = np.linalg.norm(O, axis=1)
                R = wht_R(h + 1)
                Y = V @ R.T
                L = fit_lev(Y.astype(np.float32), 4, iters=10)
                Ln = L / np.maximum(np.abs(L).max(1, keepdims=True), 1e-30)
                c = code_of(Y.astype(np.float32), L)
                s = key_weights(dict(Wq=Wq, nrm=nrm, V=V), rm_even, "w1")
                for _ in range(2):
                    U = u_of(c, Ln)
                    if mode == "anchor":
                        tk = fit_dec_key(U, V, s)
                        th = fit_dec_anchor(U, V, Wq[rm_even], O[rm_even],
                                            nrm[rm_even], 0.1, tk)
                    else:
                        th = fit_dec_mix(U, V, Wq, O, nrm, lam)
                    c = encode_cd(V, th, c, Ln, 3)
                U = u_of(c, Ln)
                if mode == "anchor":
                    tk = fit_dec_key(U, V, s)
                    th = fit_dec_anchor(U, V, Wq[rm_even], O[rm_even],
                                        nrm[rm_even], 0.1, tk)
                else:
                    th = fit_dec_mix(U, V, Wq, O, nrm, lam)
                Vhat = vhat_of(th, U)      # th maps rotated codes to unrotated V
                e = err_vhat(Vhat, dict(Wq=Wq, O=O, nrm=nrm))
                Vs.append(Vhat.astype(np.float32))
                print(f"  V kv{h} {mode} 2bit err {100*e.mean():.3f}%", flush=True)
                del V, Wq, O, nrm, Y, L, Ln, c, U, th
                gc.collect()
            Kl = [pr.K[h].astype(np.float32) for h in range(NKV)]
            e, cc = pr.err(Kl, Vs)
            s = pct(e)
            print(f"V 2-bit {mode} arm (K exact): {s['mean']:.3f}%  p99 {s['p99']:.2f}  "
                  f"worst {s['worst']:.2f}  cos {np.mean(cc):.6f}")
            np.savez(os.path.join(args.out,
                                  "v2bit.npz" if mode == "anchor" else "v2bit_mix.npz"),
                     V=np.stack(Vs).astype(np.float16))
            del Vs
            gc.collect()
        print(f"saved v2bit(_mix).npz [{time.time()-t0:.0f}s]")
        return 0

    if args.stage == "joint":
        v = np.load(os.path.join(args.out, "v2bit.npz"))["V"].astype(np.float32)
        Vhat = [v[h] for h in range(NKV)]
        gate = dict(mean=8.139, p99=21.37, worst=42.99)
        feats = {
            "K q4 blk32": [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32)
                           for h in range(NKV)],
            "K q2 blk32": [q_blk32(pr.K[h].astype(np.float64), 2).astype(np.float32)
                           for h in range(NKV)],
            "K native q2": np.load(os.path.join(args.out, "k_native_q2.npz"))["K"].astype(np.float32),
            "K M-eig alloc256": np.load(os.path.join(args.out, "k_meig_alloc256.npz"))["K"].astype(np.float32),
            "K learned alloc32": np.load(os.path.join(args.out, "k_global32.npz"))["K"].astype(np.float32),
        }
        print("\n== joint with V 2-bit (exact attention pass) ==")
        rows = []
        for name, Kl in feats.items():
            if isinstance(Kl, np.ndarray):
                Kl = [Kl[h].astype(np.float32) for h in range(NKV)]
            e, c = pr.err(Kl, Vhat)
            s = pct(e)
            print(f"  {name:<20} joint {s['mean']:7.3f}%  cos {np.mean(c):.6f}  "
                  f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}   "
                  f"gate {gate['mean']}/{gate['p99']}/{gate['worst']}", flush=True)
            rows.append(dict(k=name, mean=s["mean"], cos=float(np.mean(c)),
                             p90=s["p90"], p99=s["p99"], worst=s["worst"]))
        # K q4 + V q4 control
        Kq4 = feats["K q4 blk32"]
        Vq4 = [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        e, c = pr.err(Kq4, Vq4)
        s = pct(e)
        print(f"  K q4 + V q4 control  joint {s['mean']:7.3f}%  cos {np.mean(c):.6f}  "
              f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
              f"(gate 8.139/21.37/42.99)")
        rows.append(dict(k="K q4 + V q4", mean=s["mean"], cos=float(np.mean(c)),
                         p90=s["p90"], p99=s["p99"], worst=s["worst"]))
        with open(os.path.join(args.out, "joint.csv"), "w") as fh:
            fh.write("arm,mean,cos,p90,p99,worst\n")
            for r in rows:
                fh.write("{},{:.5f},{:.7f},{:.5f},{:.5f},{:.5f}\n".format(
                    r["k"], r["mean"], r["cos"], r["p90"], r["p99"], r["worst"]))
        print(f"wrote joint.csv [{time.time()-t0:.0f}s]")
        return 0

    if args.stage == "alpha":
        # ---- joint diagonalisation family: eigenbasis of (C + a M)
        Ms, Cs = {}, {}
        for h in range(NKV):
            Wh = pr.weights_h(h)
            Ms[h] = pr.metric(h, Wh)
            X = pr.K[h].astype(np.float64)
            Xc = X - X.mean(0)
            C = (Xc.T @ Xc) / X.shape[0]
            Cs[h] = C / np.trace(C)
            del Wh, X, Xc
        print("\n== D. learned writer map: eigenbasis of (C_k + a M) ==")
        rows = []
        best = (1e9, None)
        for a in (0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 3.0):
            Pm = []
            for h in range(NKV):
                S = Cs[h] + a * Ms[h]
                lam, U = np.linalg.eigh(0.5 * (S + S.T))
                Pm.append(U.T.astype(np.float32))
            Kl = q_arm(Pm, pr.K)
            s = pct(pr.err(Kl)[0])
            print(f"  q2 eig(C+{a:g}M)                    {s['mean']:7.3f}%  "
                  f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
                  f"32.06 B", flush=True)
            rows.append(("q2 eig(C+%gM)" % a, s, 32.06))
            del Kl
            bits, tb = [], []
            Kl = alloc_arm(pr, Pm, Ms, 256, bits, tb)
            e, c = pr.err(Kl)
            s = pct(e)
            print(f"  alloc32 eig(C+{a:g}M)              {s['mean']:7.3f}%  cos {np.mean(c):.6f}  "
                  f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
                  f"32.00+{np.mean(tb):.2f} B  alloc "
                  + "/".join(f"{x:.1f}" for x in np.mean(bits, 0)[1:]), flush=True)
            rows.append(("alloc32 eig(C+%gM)" % a, s, 32.0 + float(np.mean(tb))))
            if s["mean"] < best[0]:
                best = (s["mean"], np.stack(Kl).astype(np.float16), a, np.mean(bits, 0), np.mean(tb))
            del Kl, Pm, bits, tb
            gc.collect()
        mean_, Kbest, a, alloc, tb = best
        print(f"\n  best: alpha={a:g} mean {mean_:.3f}%  table {tb:.3f} B  "
              f"alloc {np.round(alloc,1)}", flush=True)
        np.savez(os.path.join(args.out, "k_best_alloc32.npz"), K=Kbest)
        np.savez(os.path.join(args.out, "k_best_meta.npz"), alpha=a)

        # ---- even/odd CV: fit M on even tokens, allocate, test on odd
        print("\n== E. even/odd CV of the learned map (M fitted on even tokens) ==")
        even = (np.arange(pr.nt) % 2) == 0
        odd = ~even
        for a in (0.1, 0.3, 1.0):
            Pm = []
            for h in range(NKV):
                Wh = pr.weights_h(h)
                M = pr.metric(h, Wh, tok=even)
                S = Cs[h] + a * M
                lam, U = np.linalg.eigh(0.5 * (S + S.T))
                Pm.append(U.T.astype(np.float32))
                del Wh, M
            Kl = alloc_arm(pr, Pm, Ms, 256)
            e, _ = pr.err(Kl)
            se = pct(e[even].ravel())
            so = pct(e[odd].ravel())
            print(f"  alloc32 eig(C+{a:g}M) even-fit: even {se['mean']:6.3f}%  "
                  f"odd {so['mean']:6.3f}%  all {pct(e.ravel())['mean']:6.3f}%  "
                  f"odd p99 {so['p99']:6.2f}  odd worst {so['worst']:6.2f}", flush=True)
            del Kl, Pm
            gc.collect()

        # ---- per-head table of the best arm
        print("\n== F. per-head, best arm (alloc32) ==")
        Kl = [Kbest[h].astype(np.float32) for h in range(NKV)]
        e, c = pr.err(Kl)
        for h in range(NKV):
            s = pct(e[:, 3 * h:3 * h + 3])
            print(f"  kv{h}: mean {s['mean']:7.3f}  p90 {s['p90']:6.2f}  "
                  f"p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}")
        with open(os.path.join(args.out, "alpha.csv"), "w") as fh:
            fh.write("arm,mean,p90,p99,worst,bytes\n")
            for nm, s, b in rows:
                fh.write("{},{:.5f},{:.5f},{:.5f},{:.5f},{:.3f}\n".format(
                    nm, s["mean"], s["p90"], s["p99"], s["worst"], b))
        print(f"\nwrote alpha.csv  [{time.time()-t0:.0f}s]")
        return 0

    if args.stage == "best":
        # ---- per-head alpha + global (cross-head) bit allocation at 2048 bits
        Ms, Cs = {}, {}
        for h in range(NKV):
            Wh = pr.weights_h(h)
            Ms[h] = pr.metric(h, Wh)
            X = pr.K[h].astype(np.float64)
            Xc = X - X.mean(0)
            C = (Xc.T @ Xc) / X.shape[0]
            Cs[h] = C / np.trace(C)
            del Wh, X, Xc

        def tables(a, h):
            S = Cs[h] + a * Ms[h]
            lam, U = np.linalg.eigh(0.5 * (S + S.T))
            P = U.T.astype(np.float32)
            Y = pr.K[h] @ P.T
            mse, UU = {}, {}
            for b in range(0, 6):
                if b == 0:
                    mse[0] = Y.var(0).astype(np.float64)
                    UU[0] = np.broadcast_to(Y.mean(0), Y.shape).copy()
                else:
                    L = fit_lev(Y, 1 << b, iters=6 if b > 3 else 8)
                    UU[b] = u_of(code_of(Y, L), L)
                    mse[b] = ((Y - UU[b]) ** 2).mean(0).astype(np.float64)
            lamv = np.diag(P.astype(np.float64) @ Ms[h] @ P.astype(np.float64).T)
            return P, lamv, mse, UU

        # per-head alpha by measured mean error (in-sample fit)
        print("\n== G. per-head alpha (alloc32 each) ==")
        alphas = (0.1, 0.2, 0.3, 0.5, 1.0)
        perh = np.zeros((len(alphas), NKV))
        for ai, a in enumerate(alphas):
            Pm = []
            for h in range(NKV):
                S = Cs[h] + a * Ms[h]
                lam, U = np.linalg.eigh(0.5 * (S + S.T))
                Pm.append(U.T.astype(np.float32))
            Kl = alloc_arm(pr, Pm, Ms, 256)
            e, _ = pr.err(Kl)
            perh[ai] = [pct(e[:, 3 * h:3 * h + 3])["mean"] for h in range(NKV)]
            print(f"  alpha {a:<5}: " + " ".join(f"{x:6.2f}" for x in perh[ai]), flush=True)
            del Kl, Pm
            gc.collect()
        best_a = np.array(alphas)[np.argmin(perh, 0)]
        print("  best alpha per head:", " ".join(f"{x:g}" for x in best_a))

        # global allocation: one greedy over 8x128 channels, 2048 bits total
        lam_all, mse_all = [], []
        for h in range(NKV):
            P, lamv, mse, UU = tables(float(best_a[h]), h)
            lam_all.append(lamv)
            mse_all.append(mse)
            del P, UU
            gc.collect()
        lam = np.concatenate(lam_all)
        mse_arr = np.stack([np.concatenate([mse_all[h][b] for h in range(NKV)])
                            for b in range(6)])
        bd = np.zeros(NKV * NQ, int)
        cur = mse_arr[0].copy()
        idx = np.arange(NKV * NQ)
        while bd.sum() < 2048:
            nxt = np.minimum(bd + 1, 5)
            gain = (cur - mse_arr[nxt, idx]) * lam
            d = int(np.argmax(gain))
            if gain[d] <= 1e-15:
                break
            cur[d] = mse_arr[bd[d] + 1, d]
            bd[d] += 1
        print("  global alloc hist", np.bincount(bd, minlength=6),
              " per-head bits", [int(bd[128 * h:128 * (h + 1)].sum()) for h in range(NKV)], flush=True)
        Kl = []
        for h in range(NKV):
            P, lamv, mse, UU = tables(float(best_a[h]), h)
            b = bd[128 * h:128 * (h + 1)]
            Uc = np.empty_like(pr.K[h])
            for bb in np.unique(b):
                if bb == 0:
                    Uc[:, b == 0] = UU[0][:, b == 0]
                else:
                    Uc[:, b == bb] = UU[bb][:, b == bb]
            Kl.append((Uc @ np.linalg.inv(P).T).astype(np.float32))
            del P, UU, Uc
            gc.collect()
        e, c = pr.err(Kl)
        s = pct(e)
        tb = float((2.0 * (1 << bd)).sum() / pr.nmax)
        print(f"  K global-alloc 32B: {s['mean']:7.3f}%  cos {np.mean(c):.6f}  p90 {s['p90']:6.2f}  "
              f"p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  32.00+{tb:.2f} B", flush=True)
        print("  per-head:", " ".join(f"{pct(e[:,3*h:3*h+3])['mean']:6.2f}" for h in range(NKV)))
        np.savez(os.path.join(args.out, "k_global32.npz"), K=np.stack(Kl).astype(np.float16))
        return 0

    if args.stage == "dec":
        # ---- 128x128 decoder arms on top of a 2-bit per-channel code
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from vwriter_probe import fit_dec_key, encode_cd
        Ms, Rm = {}, {}
        for h in range(NKV):
            Wh = pr.weights_h(h)
            Ms[h] = pr.metric(h, Wh)
            lam, U = np.linalg.eigh(0.5 * (Ms[h] + Ms[h].T))
            Rm[h] = U.T.astype(np.float32)
            del Wh

        def gweights(h):
            g = np.zeros(pr.nmax, np.float64)
            Wh = pr.weights_h(h)
            Vh = pr.V[h].astype(np.float64)
            Vj2 = (Vh ** 2).sum(1)
            for j3 in range(3):
                hh = h * 3 + j3
                w = Wh[:, j3, :].astype(np.float64)
                o = pr.dense[:, hh, :].astype(np.float64)
                nrm2 = (o * o).sum(1)
                d2 = Vj2[:, None] - 2 * (Vh @ o.T) + nrm2[None, :]
                g += ((w * w) * d2.T / nrm2[:, None]).sum(0)
            del Wh
            return g / g.mean()

        def fit_dec_metric(U, X, S):
            Xs = X @ S.T
            Xa = np.concatenate([np.ones((U.shape[0], 1)), U], 1)
            th = np.linalg.lstsq(Xa, Xs, rcond=None)[0]
            return th, Xs

        def run(name, basis, dec, cd=0, gkey=False):
            Kl = []
            for h in range(NKV):
                P = np.eye(NQ, dtype=np.float32) if basis == "I" else Rm[h]
                Pi = np.linalg.inv(P).T
                Y = pr.K[h] @ P.T
                L = fit_lev(Y, 4)
                Ln = L / np.maximum(np.abs(L).max(1, keepdims=True), 1e-30)
                c = code_of(Y, L)
                U = u_of(c, Ln)
                if dec == "metric":
                    M = Ms[h].astype(np.float64)
                    w, Ue = np.linalg.eigh(0.5 * (M + M.T))
                    S = (Ue * np.sqrt(np.clip(w, 1e-12 * w.max(), None))) @ Ue.T
                    for _ in range(cd + 1):
                        th, Xs = fit_dec_metric(U.astype(np.float64), Y.astype(np.float64), S)
                        if cd:
                            c = encode_cd(Xs, th, c, Ln, 2)
                            U = u_of(c, Ln)
                    th, Xs = fit_dec_metric(U.astype(np.float64), Y.astype(np.float64), S)
                    Xh = (U @ th[1:] + th[0]) @ np.linalg.inv(S)
                elif dec == "g":
                    g = gweights(h)
                    th = fit_dec_key(U.astype(np.float64), Y.astype(np.float64), g)
                    Xh = th[0] + U @ th[1:]
                else:
                    Xh = u_of(c, L)
                Kl.append((Xh @ Pi).astype(np.float32))
                del Y, L, Ln, c, U
                gc.collect()
            e, cc = pr.err(Kl)
            s = pct(e)
            print(f"  {name:<42} {s['mean']:7.3f}%  cos {np.mean(cc):.6f}  "
                  f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}", flush=True)
            return Kl

        print("\n== H. 128x128 decoder arms (2 bit/channel, 32.06 B) ==")
        np.savez(os.path.join(args.out, "k_dec_native.npz"),
                 K=np.stack(run("identity code, identity decoder", "I", None)).astype(np.float16))
        run("identity code, aggregate-metric decoder", "I", "metric")
        np.savez(os.path.join(args.out, "k_dec_meig.npz"),
                 K=np.stack(run("M-eig code, identity decoder", "M", None)).astype(np.float16))
        run("M-eig code, aggregate-metric decoder", "M", "metric")
        run("M-eig code, per-key softmax2 decoder", "M", "g")
        run("M-eig code, metric decoder + 1 CD round", "M", "metric", cd=1)
        run("identity code, metric decoder + 1 CD round", "I", "metric", cd=1)
        return 0

    if args.stage == "tail":
        # ---- IRLS tail weighting of the metric: upweight the rows with the
        # largest current error, rebuild C+aM, re-allocate globally, re-measure.
        ALPHA = [1.0, 0.3, 0.3, 0.1, 0.1, 0.1, 1.0, 0.2]
        Cs = {}
        for h in range(NKV):
            X = pr.K[h].astype(np.float64)
            Xc = X - X.mean(0)
            C = (Xc.T @ Xc) / X.shape[0]
            Cs[h] = C / np.trace(C)
            del X, Xc

        def maps_and_tables(roww, alpha):
            Pm, lamv, mse = {}, {}, {}
            for h in range(NKV):
                M = np.zeros((NQ, NQ))
                Vh = pr.V[h].astype(np.float64)
                Vj2 = (Vh ** 2).sum(1)
                for j3 in range(3):
                    hh = h * 3 + j3
                    w = pr.weights_h(h)[:, j3, :].astype(np.float64)
                    q = pr.Q[:, hh, :].astype(np.float64)
                    o = pr.dense[:, hh, :].astype(np.float64)
                    nrm2 = (o * o).sum(1)
                    d2 = Vj2[:, None] - 2 * (Vh @ o.T) + nrm2[None, :]
                    a = ((w * w) * d2.T / nrm2[:, None]).sum(1) * roww[:, j3]
                    M += (q * a[:, None]).T @ q
                M /= np.trace(M)
                S = Cs[h] + alpha[h] * M
                wv, U = np.linalg.eigh(0.5 * (S + S.T))
                P = U.T.astype(np.float32)
                Y = pr.K[h] @ P.T
                mse[h] = {}
                for b in range(6):
                    if b == 0:
                        mse[h][0] = Y.var(0).astype(np.float64)
                    else:
                        L = fit_lev(Y, 1 << b, iters=6)
                        mse[h][b] = ((Y - u_of(code_of(Y, L), L)) ** 2).mean(0).astype(np.float64)
                        del L
                lamv[h] = np.diag(P.astype(np.float64) @ M @ P.astype(np.float64).T)
                Pm[h] = P
                del M, Y
            return Pm, lamv, mse

        def build(Pm, mse, Btot=2048):
            lam = np.concatenate([lamv[h] for h in range(NKV)])
            mseA = np.stack([np.concatenate([mse[h][b] for h in range(NKV)])
                             for b in range(6)])
            idx = np.arange(NKV * NQ)
            bd = np.zeros(NKV * NQ, int)
            cur = mseA[0].copy()
            while bd.sum() < Btot:
                nxt = np.minimum(bd + 1, 5)
                gain = (cur - mseA[nxt, idx]) * lam
                d = int(np.argmax(gain))
                if gain[d] <= 1e-15:
                    break
                cur[d] = mseA[bd[d] + 1, d]
                bd[d] += 1
            Kl = []
            for h in range(NKV):
                P = Pm[h]
                Y = pr.K[h] @ P.T
                b = bd[128 * h:128 * (h + 1)]
                Uc = np.empty_like(Y)
                for bb in np.unique(b):
                    if bb == 0:
                        Uc[:, b == 0] = np.broadcast_to(Y.mean(0)[b == 0][None, :],
                                                        (Y.shape[0], int((b == 0).sum())))
                    else:
                        L = fit_lev(Y, 1 << bb, iters=6)
                        Uc[:, b == bb] = u_of(code_of(Y, L), L)[:, b == bb]
                        del L
                Kl.append((Uc @ np.linalg.inv(P).T).astype(np.float32))
                del Y, Uc
            return Kl, bd

        roww = np.ones((pr.nt, 3))
        for it in range(3):
            Pm, lamv, mse = maps_and_tables(roww, ALPHA)
            Kl, bd = build(Pm, mse)
            e, c = pr.err(Kl)
            s = pct(e)
            print(f"  tail IRLS {it}: mean {s['mean']:7.3f}%  cos {np.mean(c):.6f}  "
                  f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
                  f"perhead " + " ".join(f"{pct(e[:,3*h:3*h+3])['mean']:5.2f}"
                                         for h in range(NKV)), flush=True)
            if it == 2:
                np.savez(os.path.join(args.out, "k_tail32.npz"),
                         K=np.stack(Kl).astype(np.float16))
            # reweight: rows above the median get (e/median)^2
            med = np.median(e)
            roww = np.clip((e / max(med, 1e-9)) ** 2, 1.0, 25.0)
            del Pm, lamv, mse, Kl
            gc.collect()
        return 0

    if args.stage == "cell":
        # ---- next KV cell: K variable-rate 48/56/60 B + V 33233222 (40.06 B).
        # Split: maps, alpha and the V decoder are fit on EVEN query tokens only;
        # every number below is on the held-out ODD tokens (all=96 for reference).
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from vwriter_probe import (rows_of, key_weights, fit_dec_key,
                                   fit_dec_anchor, vhat_of, encode_cd, err_vhat)
        even = (np.arange(pr.nt) % 2) == 0
        odd = ~even
        rm_even = rows_of(even)
        row_out = []

        def rec(tag, Kind, Vhat, kb, vb, note=""):
            e, c = pr.err(Kind, Vhat)
            out = {}
            for nm, mask in (("all", np.ones(pr.nt, bool)), ("even", even), ("odd", odd)):
                out[nm] = pct(e[mask].ravel())
            s = out["odd"]
            print(f"  {tag:<42} odd {s['mean']:7.3f}%  cos {np.mean(c[odd]):.6f}  "
                  f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
                  f"| all {out['all']['mean']:6.3f}  even {out['even']['mean']:6.3f}  "
                  f"{kb+vb:5.1f} B", flush=True)
            row_out.append(dict(tag=tag, kb=kb, vb=vb, odd=s, all=out["all"],
                                even=out["even"], cos=float(np.mean(c[odd])), note=note))
            return out

        # ---------------- V 2.5-bit arm: per-head bits 33233222 (40.06 B)
        VBITS = [3, 3, 2, 3, 3, 2, 2, 2]
        Vs = []
        for h in range(NKV):
            V = pr.V[h].astype(np.float64)
            Wq = pr.weights_h(h).transpose(1, 0, 2).reshape(3 * pr.nt, pr.nmax)
            O = Wq @ V
            nrm = np.linalg.norm(O, axis=1)
            R = wht_R(h + 1)
            Y = V @ R.T
            L = fit_lev(Y.astype(np.float32), 1 << VBITS[h], iters=10)
            Ln = L / np.maximum(np.abs(L).max(1, keepdims=True), 1e-30)
            c = code_of(Y.astype(np.float32), L)
            s = key_weights(dict(Wq=Wq, nrm=nrm, V=V), rm_even, "w1")
            for _ in range(2):
                U = u_of(c, Ln)
                tk = fit_dec_key(U, V, s)
                th = fit_dec_anchor(U, V, Wq[rm_even], O[rm_even], nrm[rm_even], 0.1, tk)
                c = encode_cd(V, th, c, Ln, 3)
            U = u_of(c, Ln)
            tk = fit_dec_key(U, V, s)
            th = fit_dec_anchor(U, V, Wq[rm_even], O[rm_even], nrm[rm_even], 0.1, tk)
            Vs.append(vhat_of(th, U).astype(np.float32))
            e = err_vhat(vhat_of(th, U), dict(Wq=Wq, O=O, nrm=nrm))
            print(f"  V kv{h} {VBITS[h]}bit err {100*e.mean():.3f}%", flush=True)
            del V, Wq, O, nrm, Y, L, Ln, c, U, th, tk
            gc.collect()
        vb = NQ * float(np.mean(VBITS)) / 8.0 + NQ * 8.0 / pr.nmax
        np.savez(os.path.join(args.out, "v25_33233222.npz"),
                 V=np.stack(Vs).astype(np.float16))
        print(f"  V 33233222 arm: V-only all {pct(pr.err(pr.K, Vs)[0].ravel())['mean']:.3f}%  "
              f"({vb:.3f} B, vwriter convention 8 B/chan table)", flush=True)

        # ---------------- K variable-rate arms, even-fit
        Ms, Cs = {}, {}
        for h in range(NKV):
            Wh = pr.weights_h(h)
            Ms[h] = pr.metric(h, Wh, tok=even)
            X = pr.K[h].astype(np.float64)
            Xc = X - X.mean(0)
            C = (Xc.T @ Xc) / X.shape[0]
            Cs[h] = C / np.trace(C)
            del Wh, X, Xc
            gc.collect()

        def tables(h, a):
            S = Cs[h] + a * Ms[h]
            lam, U = np.linalg.eigh(0.5 * (S + S.T))
            P = U.T.astype(np.float32)
            Y = pr.K[h] @ P.T
            mse = {}
            for b in range(6):
                if b == 0:
                    mse[0] = Y.var(0).astype(np.float64)
                else:
                    L = fit_lev(Y, 1 << b, iters=6)
                    mse[b] = ((Y - u_of(code_of(Y, L), L)) ** 2).mean(0).astype(np.float64)
                    del L
            lamd = np.diag(P.astype(np.float64) @ Ms[h] @ P.astype(np.float64).T)
            del Y
            return P, lamd, mse

        def quant_h(h, P, b):
            Y = pr.K[h] @ P.T
            Uc = np.empty_like(Y)
            for bb in np.unique(b):
                if bb == 0:
                    Uc[:, b == 0] = np.broadcast_to(Y.mean(0)[b == 0][None, :],
                                                    (Y.shape[0], int((b == 0).sum())))
                else:
                    L = fit_lev(Y, 1 << bb, iters=6)
                    Uc[:, b == bb] = u_of(code_of(Y, L), L)[:, b == bb]
                    del L
            out = (Uc @ np.linalg.inv(P).T).astype(np.float32)
            del Y, Uc
            return out

        def head_err(Kh, h, mask):
            errs = []
            for j3 in range(3):
                hh = h * 3 + j3
                s = pr.scale * (pr.Q[mask, hh, :] @ Kh.T)
                s += np.take_along_axis(pr.BIAS[mask, hh, :], pr.IDX[mask], axis=1) + pr.neg[mask]
                s -= s.max(1, keepdims=True)
                w = np.exp(s)
                w /= w.sum(1, keepdims=True)
                o = w @ pr.V[h]
                d = pr.dense[mask, hh, :]
                errs.append(np.linalg.norm(o - d, axis=1) / np.linalg.norm(d, axis=1))
            return np.concatenate(errs)

        def greedy(lam, mseA, Btot, idx):
            bd = np.zeros(len(lam), int)
            cur = mseA[0].copy()
            while bd.sum() < Btot:
                nxt = np.minimum(bd + 1, 5)
                gain = (cur - mseA[nxt, idx]) * lam
                d = int(np.argmax(gain))
                if gain[d] <= 1e-15:
                    break
                cur[d] = mseA[bd[d] + 1, d]
                bd[d] += 1
            return bd

        ALPHAS = (0.1, 0.2, 0.3, 0.5, 1.0)
        chosen = []
        print("\n  per-head alpha (selected on even rows at 48 B):", flush=True)
        for h in range(NKV):
            best = (1e9, None)
            for a in ALPHAS:
                P, lamd, mse = tables(h, a)
                mseA = np.stack([mse[b] for b in range(6)])
                bd = greedy(lamd, mseA, 384, np.arange(NQ))
                Kh = quant_h(h, P, bd)
                e = head_err(Kh, h, even)
                if e.mean() < best[0]:
                    best = (float(e.mean()), a)
                del P, mse, mseA, Kh
                gc.collect()
            chosen.append(best[1])
            print(f"    kv{h}: alpha {best[1]:g}  even {100*best[0]:.3f}%", flush=True)

        Ps, lam_all, mse_all = [], [], []
        for h in range(NKV):
            P, lamd, mse = tables(h, chosen[h])
            Ps.append(P)
            lam_all.append(lamd)
            mse_all.append(mse)
        lam = np.concatenate(lam_all)
        mseA = np.stack([np.concatenate([mse_all[h][b] for h in range(NKV)])
                         for b in range(6)])
        idx = np.arange(NKV * NQ)

        print("\n== cell: V-exact floor (K only) and joint with V 33233222, odd test ==")
        Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Vq4 = [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        rec("K q4 blk32 + V q4 (gate control)", Kq4, Vq4, 72.0, 72.0, "gate 8.139/21.37/42.99")
        rec("K q4 blk32 + V 33233222", Kq4, Vs, 72.0, vb, "vwriter 6.831/20.80/41.30")
        rec("K q4 blk32 only (V exact)", Kq4, None, 72.0, 0.0)

        cells = {}
        for Bph in (384, 448, 480):
            Btot = Bph * NKV
            bd = greedy(lam, mseA, Btot, idx)
            Kl, tb = [], 0.0
            for h in range(NKV):
                b = bd[128 * h:128 * (h + 1)]
                Kl.append(quant_h(h, Ps[h], b))
                tb += 2.0 * float((1 << b).sum()) / pr.nmax      # all heads, per key
            kb = Btot / 8.0 / NKV + tb / NKV                      # per head: codes + table
            rec(f"K {Bph//8}B only (V exact)", Kl, None, kb, 0.0)
            rec(f"K {Bph//8}B + V 33233222", Kl, Vs, kb, vb,
                "alloc " + "/".join(str(int((bd[128*h:128*(h+1)]).sum())) for h in range(NKV)))
            cells[Bph] = (Kl, kb, bd)
            np.savez(os.path.join(args.out, f"k_cell{Bph//8}.npz"),
                     K=np.stack(Kl).astype(np.float16))

        with open(os.path.join(args.out, "cell.csv"), "w") as fh:
            fh.write("arm,k_bytes,v_bytes,total_bytes,odd_mean,odd_cos,odd_p90,odd_p99,"
                     "odd_worst,all_mean,even_mean,note\n")
            for r in row_out:
                s = r["odd"]
                fh.write("{},{:.3f},{:.3f},{:.3f},{:.5f},{:.7f},{:.5f},{:.5f},{:.5f},"
                         "{:.5f},{:.5f},{}\n".format(
                             r["tag"], r["kb"], r["vb"], r["kb"] + r["vb"],
                             s["mean"], r["cos"], s["p90"], s["p99"], s["worst"],
                             r["all"]["mean"], r["even"]["mean"],
                             r["note"].replace(",", ";")))
        print(f"\nwrote cell.csv  [{time.time()-t0:.0f}s]")
        return 0

    if args.stage == "qjl":
        # ---- QJL/RaBitQ unbiased inner-product sketch on top of the K base.
        # Base: C+alpha M map + global per-channel allocation (even fit).
        # Sketch: z = U32^T (K - Kb); 1-bit QJL signs of S z + ||z|| (QJL), or
        # 2-bit SQ of S z/||z|| (RaBitQ extended).  The estimator is linear in q,
        # so the read is K_eff = Kb + U32 S^T c and the standard attention applies.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        even = (np.arange(pr.nt) % 2) == 0
        odd = ~even
        ALPHA = [0.3, 0.1, 0.3, 0.1, 0.1, 0.1, 0.5, 0.1]   # cell selection, even rows
        V25 = np.load(os.path.join(args.out, "v25_33233222.npz"))["V"].astype(np.float32)
        V25 = [V25[h] for h in range(NKV)]
        VB = 40.063
        Ms, Cs, Ps, U32 = {}, {}, [], {}
        for h in range(NKV):
            Wh = pr.weights_h(h)
            Ms[h] = pr.metric(h, Wh, tok=even)
            X = pr.K[h].astype(np.float64)
            Xc = X - X.mean(0)
            C = (Xc.T @ Xc) / X.shape[0]
            Cs[h] = C / np.trace(C)
            S = Cs[h] + ALPHA[h] * Ms[h]
            lam, U = np.linalg.eigh(0.5 * (S + S.T))
            Ps.append(U.T.astype(np.float32))
            lam2, U2 = np.linalg.eigh(0.5 * (Ms[h] + Ms[h].T))
            U32[h] = U2[:, -32:].astype(np.float32)        # top-32 query directions
            del Wh, X, Xc, C, S
            gc.collect()
        SG = {h: np.random.default_rng(7000 + h).standard_normal((32, 32)).astype(np.float32)
              for h in range(NKV)}                            # QJL Gaussian signs
        SGO = {h: np.linalg.qr(SG[h])[0].astype(np.float32)
               for h in range(NKV)}                           # orthogonal for 2-bit recon

        def tables(h):
            Y = pr.K[h] @ Ps[h].T
            mse = {}
            for b in range(6):
                if b == 0:
                    mse[0] = Y.var(0).astype(np.float64)
                else:
                    L = fit_lev(Y, 1 << b, iters=6)
                    mse[b] = ((Y - u_of(code_of(Y, L), L)) ** 2).mean(0).astype(np.float64)
                    del L
            lamd = np.diag(Ps[h].astype(np.float64) @ Ms[h] @ Ps[h].astype(np.float64).T)
            del Y
            return lamd, mse

        lam_all, mse_all = [], []
        for h in range(NKV):
            lamd, mse = tables(h)
            lam_all.append(lamd)
            mse_all.append(mse)
        lam = np.concatenate(lam_all)
        mseA = np.stack([np.concatenate([mse_all[h][b] for h in range(NKV)])
                         for b in range(6)])
        idx = np.arange(NKV * NQ)

        def base_arm(Bph):
            Btot = Bph * NKV
            bd = np.zeros(NKV * NQ, int)
            cur = mseA[0].copy()
            while bd.sum() < Btot:
                nxt = np.minimum(bd + 1, 5)
                gain = (cur - mseA[nxt, idx]) * lam
                d = int(np.argmax(gain))
                if gain[d] <= 1e-15:
                    break
                cur[d] = mseA[bd[d] + 1, d]
                bd[d] += 1
            Kl, tb = [], 0.0
            for h in range(NKV):
                b = bd[128 * h:128 * (h + 1)]
                Y = pr.K[h] @ Ps[h].T
                Uc = np.empty_like(Y)
                for bb in np.unique(b):
                    if bb == 0:
                        Uc[:, b == 0] = np.broadcast_to(Y.mean(0)[b == 0][None, :],
                                                        (Y.shape[0], int((b == 0).sum())))
                    else:
                        L = fit_lev(Y, 1 << bb, iters=6)
                        Uc[:, b == bb] = u_of(code_of(Y, L), L)[:, b == bb]
                        del L
                Kl.append((Uc @ np.linalg.inv(Ps[h]).T).astype(np.float32))
                tb += 2.0 * float((1 << b).sum()) / pr.nmax
                del Y, Uc
                gc.collect()
            return Kl, Bph / 8.0 + tb / NKV, bd

        def sketch_arm(Kl, kind, nb=2):
            """kind 'qjl1' (m=32 signs, +2 B f16 norm) or 'rbq2' (32x2 bit, +2 B norm)."""
            Kq = []
            for h in range(NKV):
                r = (pr.K[h].astype(np.float64) - Kl[h].astype(np.float64))
                z = r @ U32[h]                       # (n,32) top-32 residual
                n = np.linalg.norm(z, axis=1)
                if nb == 1:                          # exact 1 B norm: u8, 0.4% steps
                    nm = float(n.max())
                    n = np.round(n / max(nm, 1e-30) * 255.0) / 255.0 * nm
                zn = z / np.maximum(n, 1e-30)[:, None]
                S = SG[h] if kind == "qjl1" else SGO[h]
                y = zn @ S.T                         # rotated unit vector
                if kind == "qjl1":
                    sg = np.where(y >= 0, 1.0, -1.0).astype(np.float64)
                    c = np.sqrt(np.pi / 2.0) / 32.0 * n[:, None] * sg
                else:
                    lev = fit_lev(y.astype(np.float32), 4, iters=10)
                    yq = u_of(code_of(y.astype(np.float32), lev), lev).astype(np.float64)
                    c = n[:, None] * yq
                delta = (c @ S.astype(np.float64)) @ U32[h].T
                Kq.append((Kl[h].astype(np.float64) + delta).astype(np.float32))
                del r, z, n, zn, y, c, delta
                gc.collect()
            return Kq

        def rec(tag, Kl, Vl, kb, vb, note=""):
            e, c = pr.err(Kl, Vl)
            s = pct(e[odd].ravel())
            s_all = pct(e.ravel())
            print(f"  {tag:<36} odd {s['mean']:7.3f}%  cos {np.mean(c[odd]):.6f}  "
                  f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
                  f"| all {s_all['mean']:6.3f}  {kb+vb:6.2f} B  {note}", flush=True)
            return dict(tag=tag, kb=kb, vb=vb, odd=s, all=s_all, cos=float(np.mean(c[odd])), note=note)

        # score error at the failing key, base vs qjl (bias check)
        def key_err(tag, Kl, t=85, hh=5, j=3581):
            kv = hh // 3
            s_true = pr.scale * (pr.Q[t, hh, :] @ pr.K[kv].T)
            s_est = pr.scale * (pr.Q[t, hh, :] @ Kl[kv].T)
            ds = float(s_true[j] - s_est[j]) / float(pr.scale)
            print(f"    {tag}: score err at t{t}/h{hh}/key{j} = {ds:+.2f} q.K units "
                  f"({float(pr.scale)*ds:+.3f} pts)", flush=True)

        print("\n== QJL / RaBitQ K sketch, even fit / odd test ==")
        rows = []
        Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        rows.append(rec("K q4 blk32 (reference)", Kq4, None, 72.0, 0.0))
        rows.append(rec("K q4 blk32 + V25", Kq4, V25, 72.0, VB))

        base = {}
        for Bph in (360, 336, 384):
            Kl, kb, bd = base_arm(Bph)
            base[Bph] = (Kl, kb, bd)
            rows.append(rec(f"K base {Bph//8}B only", Kl, None, kb, 0.0))
            rows.append(rec(f"K base {Bph//8}B + V25", Kl, V25, kb, VB))
            key_err(f"base {Bph//8}B", Kl)

        # 1-bit QJL on 32 dims: +4 B signs +2 B f16 norm
        for Bph in (384, 360):
            Kl, kb, bd = base[Bph]
            Kq = sketch_arm(Kl, "qjl1")
            rows.append(rec(f"K {Bph//8}B + QJL1x32 (f16 norm)", Kq, None, kb + 6.0, 0.0,
                            "bias check"))
            rows.append(rec(f"K {Bph//8}B + QJL1x32 + V25", Kq, V25, kb + 6.0, VB))
            key_err(f"base {Bph//8}B + QJL1", Kq)
            np.savez(os.path.join(args.out, f"k_qjl1_{Bph//8}.npz"),
                     K=np.stack(Kq).astype(np.float16))

        # 2-bit RaBitQ variant: 32 dims x 2 bit = 8 B + 2 B norm
        for Bph in (336, 384):
            Kl, kb, bd = base[Bph]
            Kq = sketch_arm(Kl, "rbq2")
            rows.append(rec(f"K {Bph//8}B + RBQ2x32 (f16 norm)", Kq, None, kb + 10.0, 0.0))
            rows.append(rec(f"K {Bph//8}B + RBQ2x32 + V25", Kq, V25, kb + 10.0, VB))
            key_err(f"base {Bph//8}B + RBQ2", Kq)
            np.savez(os.path.join(args.out, f"k_rbq2_{Bph//8}.npz"),
                     K=np.stack(Kq).astype(np.float16))

        # --- co-design: M eigenbasis base, sketch subspace = base channels 0..31
        Ps_save, U32_save = Ps, U32
        Ps = [np.linalg.eigh(0.5 * (Ms[h] + Ms[h].T))[1][:, ::-1].T.astype(np.float32)
              for h in range(NKV)]
        U32 = {h: Ps[h][:32].T.copy() for h in range(NKV)}
        lam_all, mse_all = [], []
        for h in range(NKV):
            lamd, mse = tables(h)
            lam_all.append(lamd)
            mse_all.append(mse)
        lam = np.concatenate(lam_all)
        mseA = np.stack([np.concatenate([mse_all[h][b] for h in range(NKV)])
                         for b in range(6)])
        for Bph in (336, 360):
            Kl, kb, bd = base_arm(Bph)
            rows.append(rec(f"K Meig {Bph//8}B only", Kl, None, kb, 0.0))
            Kq = sketch_arm(Kl, "rbq2")
            rows.append(rec(f"K Meig {Bph//8}B + RBQ2x32", Kq, None, kb + 10.0, 0.0))
            rows.append(rec(f"K Meig {Bph//8}B + RBQ2x32 + V25", Kq, V25, kb + 10.0, VB))
            np.savez(os.path.join(args.out, f"k_meig_rbq2_{Bph//8}.npz"),
                     K=np.stack(Kq).astype(np.float16))
        Ps, U32 = Ps_save, U32_save

        # --- learned sketch basis: top-32 of M^{1/2} E_r M^{1/2} (E_r = base residual cov)
        for Bph in (336, 384):
            Kl, kb, bd = base[Bph]
            Ures = {}
            for h in range(NKV):
                r = (pr.K[h].astype(np.float64) - Kl[h].astype(np.float64))
                Er = (r.T @ r) / r.shape[0]
                M = Ms[h]
                w, V = np.linalg.eigh(0.5 * (M + M.T))
                Mh = (V * np.sqrt(np.clip(w, 0.0, None))) @ V.T
                B = Mh @ Er @ Mh
                lam, U = np.linalg.eigh(0.5 * (B + B.T))
                Ures[h] = U[:, -32:].astype(np.float32)
                if h == 0:
                    frac = float(lam[-32:].sum() / lam.sum())
                    print(f"    residual-basis top-32 captures {frac:.3f} of the score-error "
                          f"variance (base {Bph//8}B)", flush=True)
            U32_save = U32
            U32 = Ures
            Kq = sketch_arm(Kl, "rbq2")
            rows.append(rec(f"K {Bph//8}B + RBQ2x32 (res basis)", Kq, None, kb + 10.0, 0.0))
            rows.append(rec(f"K {Bph//8}B + RBQ2x32 resbasis + V25", Kq, V25, kb + 10.0, VB))
            np.savez(os.path.join(args.out, f"k_rbq2res_{Bph//8}.npz"),
                     K=np.stack(Kq).astype(np.float16))
            U32 = U32_save

        # --- u8 norm variants (9 B sketch: 8 B signs + 1 B norm) to fit <= 52 B
        for Bph in (336, 360, 384):
            Kl, kb, bd = base[Bph]
            Kq = sketch_arm(Kl, "rbq2", nb=1)
            rows.append(rec(f"K {Bph//8}B + RBQ2x32 u8norm", Kq, None, kb + 9.0, 0.0))
            rows.append(rec(f"K {Bph//8}B + RBQ2x32 u8norm + V25", Kq, V25, kb + 9.0, VB))
            np.savez(os.path.join(args.out, f"k_rbq2u8_{Bph//8}.npz"),
                     K=np.stack(Kq).astype(np.float16))

        # --- sketch-aware allocation: downweight base lambda on the U32 channels
        # (the sketch multiplies their variance by 0.34^2; shift bits to the complement)
        lam_sw, mse_sw = [], []
        for h in range(NKV):
            lamd, mse = tables(h)
            ov = np.sum((Ps[h].astype(np.float64) @ U32[h].astype(np.float64)) ** 2, axis=1)
            lam_sw.append(lamd * (1.0 - 0.884 * ov))
            mse_sw.append(mse)
        lam = np.concatenate(lam_sw)
        mseA = np.stack([np.concatenate([mse_sw[h][b] for h in range(NKV)])
                         for b in range(6)])
        for Bph in (336, 360):
            Kl, kb, bd = base_arm(Bph)
            rows.append(rec(f"K {Bph//8}B swalloc only", Kl, None, kb, 0.0))
            Kq = sketch_arm(Kl, "rbq2", nb=1)
            rows.append(rec(f"K {Bph//8}B swalloc + RBQ2", Kq, None, kb + 9.0, 0.0))
            rows.append(rec(f"K {Bph//8}B swalloc + RBQ2 + V25", Kq, V25, kb + 9.0, VB))
            np.savez(os.path.join(args.out, f"k_swalloc_rbq2_{Bph//8}.npz"),
                     K=np.stack(Kq).astype(np.float16))

        with open(os.path.join(args.out, "qjl.csv"), "w") as fh:
            fh.write("arm,k_bytes,v_bytes,total_bytes,odd_mean,odd_cos,odd_p90,odd_p99,"
                     "odd_worst,all_mean,note\n")
            for r in rows:
                s = r["odd"]
                fh.write("{},{:.3f},{:.3f},{:.3f},{:.5f},{:.7f},{:.5f},{:.5f},{:.5f},"
                         "{:.5f},{}\n".format(
                             r["tag"], r["kb"], r["vb"], r["kb"] + r["vb"], s["mean"],
                             r["cos"], s["p90"], s["p99"], s["worst"], r["all"]["mean"],
                             r["note"].replace(",", ";")))
        print(f"\nwrote qjl.csv  [{time.time()-t0:.0f}s]")
        return 0

    if args.stage == "vblock":
        # V as a rank-1-per-block summary: store mean(V_b) only, read B/1 fewer V bytes.
        # out = sum_i w_i * vbar_{b(i)} = sum_b mass_b * vbar_b.  Exact K, exact softmax.
        # The error is the within-block weighted deviation; it is small iff the softmax
        # near-uniform (the 500K measurement: top-1 3.5%, ~130 effective keys).
        print("\n== V block-summary arm (rank-1 per block, f16 block means) ==", flush=True)
        Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Vq4 = [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]

        def rep(tag, Kl, Vl, bkey):
            e, c = pr.err(Kl, Vl)
            s = pct(e.ravel())
            print(f"  {tag:<38} mean {s['mean']:7.3f}%  p99 {s['p99']:6.2f}  "
                  f"worst {s['worst']:6.2f}  cos {np.mean(c):.6f}  {bkey:7.2f} B/key",
                  flush=True)
            return s

        rep("K exact + V exact f16 (sanity)", pr.K, pr.V, 256.0)
        vq = rep("K exact + V q4 blk32 (control)", pr.K, Vq4, 64.0)
        rep("K q4 + V q4 blk32 (control)", Kq4, Vq4, 72.0 + 64.0)

        for B in (16, 32, 64, 128, 256, 512, 1024):
            Vb = []
            for h in range(NKV):
                Vh = pr.V[h]
                n = Vh.shape[0]
                nb = (n + B - 1) // B
                pad = nb * B - n
                X = np.pad(Vh, ((0, pad), (0, 0)), mode="edge") if pad else Vh
                M = X.reshape(nb, B, -1).mean(1).astype(np.float16).astype(np.float32)
                Vb.append(np.repeat(M, B, axis=0)[:n].copy())
            bkey = 256.0 / B
            sb = rep(f"K exact + V block{B} mean", pr.K, Vb, bkey)
            sj = rep(f"K q4 + V block{B} mean", Kq4, Vb, 72.0 + bkey)
            print(f"    -> V-only err {sb['mean']:6.3f}% vs q4 V {vq['mean']:6.3f}%  "
                  f"joint {sj['mean']:6.3f}% vs q4 32.722%", flush=True)

        # Hybrid: block mean + per-key 2-bit residual on the same blocks
        # (bytes = 256/B + 32) -- only worth it if the pure mean is close.
        for B in (64, 128):
            Vh2 = []
            for h in range(NKV):
                Vh = pr.V[h]
                n = Vh.shape[0]
                nb = (n + B - 1) // B
                pad = nb * B - n
                X = np.pad(Vh, ((0, pad), (0, 0)), mode="edge") if pad else Vh
                M = X.reshape(nb, B, -1).mean(1).astype(np.float16).astype(np.float32)
                R = (Vh - np.repeat(M, B, axis=0)[:n]).astype(np.float64)
                Rq = q_blk32(R, 2).astype(np.float32)
                Vh2.append((np.repeat(M, B, axis=0)[:n] + Rq).astype(np.float32))
            rep(f"K exact + V block{B} mean + q2 res", pr.K, Vh2, 256.0 / B + 32.0)
        return 0

    if args.arm == "bms":
        # SealKV (arXiv 2612.02036): subtract a per-channel block mean (BMS) shared by
        # B consecutive tokens, keep it as one record, then code the RESIDUAL per token
        # with a per-token scale and a fixed unit-variance Gaussian Lloyd codebook.
        # The mean is added back in attention as one rank-1 term per block, so the codes
        # spend their bits on token-specific variation. This is a subtraction, not a
        # replacement: the per-key residual is still coded.
        even = (np.arange(pr.nt) % 2) == 0
        odd = ~even
        Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Vq4 = [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        srft_report("q4 K control (72 B)", pr.err(Kq4), 72.0, even, odd, t0)
        srft_report("q4 K + q4 V control (136 B)", pr.err(Kq4, Vq4), 136.0, even, odd, t0)

        def bms_code(X, B, bits, sink, levels):
            n, d = X.shape
            nb = (n + B - 1) // B
            pad = nb * B - n
            Xp = np.pad(X, ((0, pad), (0, 0)), mode="edge") if pad else X
            M = Xp.reshape(nb, B, d).mean(1)
            Mh = M.astype(np.float16).astype(np.float32)
            Mp = np.repeat(Mh, B, axis=0)[:n]
            E = X - Mp
            rho = E.std(1, keepdims=True)
            rho_h = rho.astype(np.float16).astype(np.float32)
            U = E / np.maximum(rho, 1e-8)
            L = levels[bits]
            idx = np.abs(U[:, :, None] - L[None, None, :]).argmin(2)
            Y = Mp + L[idx] * rho_h
            if sink:
                Y[:sink] = X[:sink]
            return Y.astype(np.float32)

        levels = {2: srft_levels(2), 3: srft_levels(3)}
        for B in (32, 64, 128):
            for bits in (2, 3):
                Kb = [bms_code(pr.K[h], B, bits, 16, levels) for h in range(NKV)]
                bkey = bits * NQ / 8.0 + 2.0 + 2.0 * NQ / B
                sk = srft_report(f"BMS K b{bits} B{B} sink16 (16B tokens)", pr.err(Kb), bkey, even, odd, t0)
                Vb = [bms_code(pr.V[h], B, bits, 16, levels) for h in range(NKV)]
                bj = bkey + bits * NQ / 8.0 + 2.0 + 2.0 * NQ / B
                sj = srft_report(f"BMS K + BMS V b{bits} B{B}", pr.err(Kb, Vb), bj, even, odd, t0)
                v40_path = os.path.join(args.out, "v25_33233222.npz")
                if os.path.exists(v40_path):
                    V40 = np.load(v40_path)["V"].astype(np.float32)
                    if V40.shape[0] != NKV:
                        V40 = V40.reshape(NKV, -1, NQ)
                    srft_report(f"BMS K b{bits} B{B} + V40 (K+40.1 B)",
                                pr.err(Kb, [V40[h] for h in range(NKV)]), bkey + 40.063, even, odd, t0)
                print(f"    gate K-only <=4.338/12.46/42.99 -> {'PASS' if (sk['mean']<=4.338 and sk['p99']<=12.46 and sk['worst']<=42.99) else 'FAIL'}; "
                      f"joint <=6.179/21.20/41.74 -> {'PASS' if (sj['mean']<=6.179 and sj['p99']<=21.20 and sj['worst']<=41.74) else 'FAIL'}",
                      flush=True)
        return 0

    if args.stage == "sparsev":
        # The inverse of vblock: attention is sparse (neff ~130 of 16160), so read V
        # only for the blocks that carry the mass, renormalise over them, skip the rest.
        # Bytes read = selected blocks / all blocks; K is still read in full (already needed
        # for the scores), so this is a pure V-byte cut.
        print("\n== sparse V: top-mass blocks only (exact K, exact V, renormalised) ==", flush=True)
        B = 32
        for p in (0.90, 0.95, 0.98, 0.99, 0.995, 0.999):
            errs, fracs, tails = [], [], []
            for kv in range(NKV):
                Vh = pr.V[kv]
                n = Vh.shape[0]
                nb = (n + B - 1) // B
                pad = nb * B - n
                Vp = np.pad(Vh, ((0, pad), (0, 0)), mode="edge") if pad else Vh
                for j3 in range(3):
                    h = kv * 3 + j3
                    s = pr.scale * (pr.Q[:, h, :] @ pr.K[kv].T)
                    s += np.take_along_axis(pr.BIAS[:, h, :], pr.IDX, axis=1) + pr.neg
                    s -= s.max(1, keepdims=True)
                    w = np.exp(s)
                    w /= w.sum(1, keepdims=True)
                    wp = np.pad(w, ((0, 0), (0, pad))) if pad else w
                    Wb = wp.reshape(pr.nt, nb, B).sum(2)
                    order = np.argsort(-Wb, axis=1)
                    cum = np.take_along_axis(Wb, order, 1).cumsum(1)
                    need = (cum < p).sum(1) + 1
                    keep = np.zeros((pr.nt, nb), bool)
                    np.put_along_axis(keep, order, np.arange(nb)[None, :] < need[:, None], axis=1)
                    kmask = np.repeat(keep, B, axis=1)[:, :n]
                    wt = w * kmask
                    wt /= np.maximum(wt.sum(1, keepdims=True), 1e-30)
                    out = wt @ Vh
                    d = out - pr.dense[:, h, :]
                    errs.append(np.sqrt((d * d).sum(1) / np.maximum((pr.dense[:, h, :] ** 2).sum(1), 1e-30)))
                    fracs.append(need / nb)
                    tails.append(1.0 - cum[np.arange(pr.nt), need - 1])
            e = np.concatenate(errs) * 100.0
            f = np.concatenate(fracs)
            tl = np.concatenate(tails)
            s = pct(e)
            print(f"  p={p:.3f}  err mean {s['mean']:6.3f}%  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
                  f"| V read {100*np.mean(f):6.2f}% of blocks (p50 {100*np.median(f):5.1f}%)  "
                  f"bytes {64.0*np.mean(f):6.2f} B/key  | dropped mass mean {100*np.mean(tl):.3f}%",
                  flush=True)
        return 0

    raise SystemExit(f"unknown stage {args.stage}")


if __name__ == "__main__":
    sys.exit(main())
