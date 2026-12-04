#!/usr/bin/env python
"""Pack the clean attention-output V decoder into the V40 container and decode
from the bytes (CPU round trip).

Container per (layer, KV head):
  codes   n_keys x (bits*16) B, V40 bit-plane layout (bit d of plane k = bit k of dim d)
  lv      128 x 2^bits f16, channel-major, normalised to max |level| = 1
  b       128 f32
  A       128 x 128 f16, row i = out dim, col d = code channel
  read    y_i = b_i + sum_d A[i][d] * lv[d][code_d]
          = b + (sum_key w_key u_key) @ A^T      (the reduce's b + A z)

The fit is the clean `cd_q72W.1` arm: per-channel Lloyd in WHT, w1-anchored
output decoder fitted through the *read-time* q4 K weights, 2 rounds x 3 CD
sweeps, final decoder refit through the q4-K weights.  Fit rows: 48 even query
tokens x 3 query heads (144 rows), no odd-token leakage.

Usage: python scripts/decv_pack.py [--out results/raw/decv]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kwriter_probe import Probe, NKV, pct, q_blk32  # noqa: E402
from oscar_probe import wht_R  # noqa: E402
from vwriter_probe import fit_dec_key, fit_dec_anchor  # noqa: E402
import decv_probe as dv  # noqa: E402

VBITS = dv.VBITS
HD = 128


def pack_planes(codes, bits):
    """(n,128) codes -> (n, bits*16) bytes, V40 plane layout."""
    out = np.empty((codes.shape[0], bits * 16), np.uint8)
    for k in range(bits):
        b = ((codes >> k) & 1).astype(np.uint8)
        out[:, k * 16:(k + 1) * 16] = np.packbits(b, axis=1, bitorder="little")
    return out


def unpack_planes(rows, bits):
    n = rows.shape[0]
    codes = np.zeros((n, HD), np.int32)
    for k in range(bits):
        b = np.unpackbits(rows[:, k * 16:(k + 1) * 16], axis=1, bitorder="little")
        codes |= b.astype(np.int32) << k
    return codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=r"results\raw\kv16-16k\dump")
    ap.add_argument("--out", default=r"results\raw\decv")
    ap.add_argument("--ckpt", default=dv.CKPT)
    ap.add_argument("--mu", type=float, default=0.1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    pr = Probe(a.dump)
    even = (np.arange(pr.nt) % 2) == 0
    odd = ~even
    fit_rows = np.repeat(even, 3)
    Kb, Vb, maxk = dv.load_ckpt(a.ckpt)
    shift, frac = dv.find_shift(pr, Kb, maxk)
    print(f"dump nt={pr.nt} keys={pr.nmax}; ckpt shift {shift} ({frac:.0%})", flush=True)

    Kq72 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
    pack = {}
    for h in range(NKV):
        V = pr.V[h].astype(np.float64)
        R = wht_R(h + 1)
        Y = V @ R.T
        L = dv.fit_lev(Y.astype(np.float32), 1 << VBITS[h], iters=10)
        Ln = L / np.maximum(np.abs(L).max(1, keepdims=True), 1e-30)
        c = dv.code_of(Y.astype(np.float32), L)
        Wd = dv.weights_with(pr, pr.K[h], h).reshape(-1, pr.nmax)
        Wq = dv.weights_with(pr, Kq72[h], h).reshape(-1, pr.nmax)
        O = pr.dense[:, 3 * h:3 * h + 3, :].reshape(-1, HD).astype(np.float64)
        nf = np.linalg.norm(O, axis=1)
        Wdf, Wqf, Of, nff = Wd[fit_rows], Wq[fit_rows], O[fit_rows], nf[fit_rows]
        s = dv.key_weights(dict(Wq=Wd, nrm=nf, V=pr.V[h]), fit_rows, "w1")
        U0, tk0 = dv.v_codes(pr.V[h], h, R)[0], None
        tk0 = fit_dec_key(U0, V, s)
        U, th, c = dv.encode_arm(V, h, U0, tk0, c, Ln, Wdf, Of, nff, s, a.mu, 2)
        # final decoder refit through the read-time weights (cd_q72W arm)
        tk = fit_dec_key(U, V, s)
        th = fit_dec_anchor(U, V, Wqf, Of, nff, a.mu, tk)
        Vf = (th[0] + U @ th[1:]).astype(np.float32)
        eh = (np.linalg.norm(Wq @ Vf.astype(np.float64) - O, axis=1) / nf).reshape(-1, 3)
        print(f"  kv{h} fit: in-sample joint {100*eh[odd].mean():6.3f}%", flush=True)
        # codes -> planes -> stored
        rows = pack_planes(c, VBITS[h])
        pack[f"rows{h}"] = rows
        pack[f"lv{h}"] = Ln.astype(np.float16)               # 128 x 2^b, normalised
        pack[f"b{h}"] = th[0].astype(np.float32)             # 128
        pack[f"A{h}"] = th[1:].T.astype(np.float16)          # 128 out x 128 chan
        del V, Y, L, c, U, th, Wd, Wq, O, nf, Wdf, Wqf, Of, nff, s, Vf
    np.savez(os.path.join(a.out, "v40clean-16k-l5.npz"),
             bits=np.array(VBITS), n_keys=pr.nmax, shift=shift, **pack)
    print(f"  packed {os.path.join(a.out, 'v40clean-16k-l5.npz')}  [{time.time()-t0:.0f}s]",
          flush=True)

    # ---------------- decode from the stored bytes only
    z = np.load(os.path.join(a.out, "v40clean-16k-l5.npz"))
    Vhat = []
    for h in range(NKV):
        lv = z[f"lv{h}"].astype(np.float32)                  # (128, 2^b)
        b = z[f"b{h}"].astype(np.float32)                    # (128,)
        A = z[f"A{h}"].astype(np.float32)                    # (128 out, 128 chan)
        c = unpack_planes(z[f"rows{h}"], VBITS[h])
        u = lv[np.arange(HD)[None, :], c]                    # (n,128) norm levels
        Vhat.append((b + u @ A.T).astype(np.float32))        # y = b + u A^T
    for tag, Kl in (("V-only (K f16)", pr.K), ("joint + K q4 72B", Kq72)):
        e, _ = pr.err(Kl, Vhat)
        s = pct(e[odd].ravel())
        print(f"  FROM BYTES {tag:<20} odd {s['mean']:7.3f}%  p90 {s['p90']:6.2f}  "
              f"p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  | all {pct(e.ravel())['mean']:6.3f}",
              flush=True)
    # bit accounting
    tb = sum(128 * (1 << b) * 2 for b in VBITS) / pr.nmax / NKV
    ab = sum(128 * 128 * 2 + 128 * 4 for _ in VBITS) / pr.nmax / NKV
    print(f"  bytes: codes {sum(128*b for b in VBITS)/8/NKV:.3f} + lv {tb:.4f} "
          f"= {sum(128*b for b in VBITS)/8/NKV + tb:.4f} B/key/head at {pr.nmax} keys; "
          f"A+b {ab:.4f} B/key/head here, 0.0013 at 500K (layer weights, not KV)", flush=True)
    print(f"  done [{time.time()-t0:.0f}s]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())



