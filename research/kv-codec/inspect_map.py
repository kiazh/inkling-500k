"""Inspect the learned map: per-head reconstruction, rotation alignment, energy spread."""
import os
import numpy as np
from common import Dump, OUT, NKV, D
from probe import wht

CACHE = os.path.join(OUT, "sketch")
R_H = wht()


def recon(prefix, rate, kv, d, W):
    nsplit, bits = rate
    z = np.load(os.path.join(CACHE, f"{prefix}-{nsplit}x{bits}-kv{kv}.npz"))
    cent = z["cent"]; codes = z["codes"]; R = z["R"]; mu = z["mu"]
    Xw = (np.asarray(d.K[kv]) - mu) @ W[kv].T
    Y = Xw @ R.T
    dim = D // nsplit
    Yhat = np.empty_like(Y)
    for s in range(nsplit):
        Yhat[:, s * dim:(s + 1) * dim] = cent[s][codes[:, s]]
    err = np.linalg.norm(Y - Yhat) / np.linalg.norm(Y)
    return err, R, Y


def main():
    d = Dump()
    z = np.load(os.path.join(CACHE, "whiten.npz")); W = z["W"]
    print("kv  pq8x8  wht8x8  opq8x8   |  cos(opq,wht)")
    for kv in range(NKV):
        e1, _, _ = recon("pq", (8, 8), kv, d, W)
        e2, _, _ = recon("wht", (8, 8), kv, d, W)
        e3, R, Y = recon("opq", (8, 8), kv, d, W)
        cos = float((R * R_H).sum() / D)
        # energy by split in the coding space
        dim = D // 8
        e = np.array([(Y[:, s * dim:(s + 1) * dim] ** 2).sum() for s in range(8)])
        e = e / e.sum()
        print(f"{kv}  {e1*100:5.1f}%  {e2*100:6.1f}%  {e3*100:6.1f}%   |  {cos:+.3f}   "
              f"split E% {np.round(e*100,1)}")
    # OPQ rotation vs WHT across heads: count how many WHT coefficients dominate R rows
    print("\nrotation structure: for each head, max |R_ij| and the fraction of R energy")
    for kv in range(NKV):
        zz = np.load(os.path.join(CACHE, f"opq-8x8-kv{kv}.npz")); R = zz["R"]
        print(f"  kv{kv}: max|R| {np.abs(R).max():.3f}  rms {np.sqrt((R**2).mean()):.4f}  "
              f"cos(WHT) {float((R*R_H).sum()/D):+.3f}")


if __name__ == "__main__":
    main()
