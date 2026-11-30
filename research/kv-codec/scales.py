"""Learned per-channel scales (QAT-lite) at 1 and 2 bits/dim.

Per-channel symmetric 1-bit: level = mean(|x_d|) (closed-form MSE optimum).
Per-channel 2-bit: 4-level 1D Lloyd per channel on a sample.
Bytes: bits*128/8 per tensor + 128 scales * 2 B amortized.
"""
import os, sys
import numpy as np
from common import Dump, OUT, NKV, D, report, fmt
from gguf_svd import eval_proj, summarize
from probe import wht

R = wht()


def q1_channel(X, sample=32768, seed=0):
    rng = np.random.default_rng(seed)
    s = X[rng.choice(X.shape[0], min(sample, X.shape[0]), replace=False)]
    lev = np.abs(s).mean(0)                      # [128]
    return np.sign(X) * lev, 128 * 1 / 8 + 128 * 2 / X.shape[0]


def q2_channel(X, sample=32768, iters=12, seed=0):
    rng = np.random.default_rng(seed)
    s = X[rng.choice(X.shape[0], min(sample, X.shape[0]), replace=False)]
    sd = s.std(0) + 1e-6
    # init 4 levels at +-0.5 sd, +-1.5 sd (Gaussian-ish)
    L = np.stack([-1.5 * sd, -0.5 * sd, 0.5 * sd, 1.5 * sd], 1)   # [128,4]
    for _ in range(iters):
        d = np.abs(s[:, :, None] - L[None, :, :])                  # [n,128,4]
        lab = d.argmin(2)
        for j in range(4):
            m = lab == j
            cnt = m.sum(0)
            L[:, j] = np.where(cnt > 0, (s * m).sum(0) / np.maximum(cnt, 1), L[:, j])
    d = np.abs(X[:, :, None] - L[None, :, :])
    lab = d.argmin(2)
    out = np.take_along_axis(L[None, :, :], lab[:, :, None], 2)[:, :, 0]
    return out, 128 * 2 / 8 + 128 * 2 / X.shape[0]


def main():
    bits = int(sys.argv[1])
    d = Dump(); outs = np.load(os.path.join(OUT, "refs.npz"))["out"]
    errs = []; sp = []; sq = []
    for kv in range(NKV):
        Kx = np.asarray(d.K[kv]) @ R.T
        Vx = np.asarray(d.V[kv]) @ R.T
        if bits == 1:
            Kq, bK = q1_channel(Kx); Vq, bV = q1_channel(Vx)
        else:
            Kq, bK = q2_channel(Kx); Vq, bV = q2_channel(Vx)
        Kh = Kq @ R; Vh = Vq @ R
        e, a, b = eval_proj(d, outs, kv, Kh, Vh)
        errs.append(e); sp.append(a); sq.append(b)
        del Kx, Vx, Kq, Vq, Kh, Vh
    B = (bits * 128 / 8) * 2
    summarize(np.concatenate(errs), np.concatenate(sp, 1), np.concatenate(sq, 1),
              f"per-channel {bits}bit WHT", B)


if __name__ == "__main__":
    main()
