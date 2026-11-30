"""Dense VQ codec: decode K and V from learned OPQ codes and run dense attention."""
import os, sys, time
import numpy as np
from common import Dump, OUT, NQ, NKV, D, report, fmt
from selector import PqSketch
from gguf_svd import eval_proj, summarize

CACHE = os.path.join(OUT, "sketch")


def decode(kv, prefix, rate, side):
    nsplit, bits = rate
    z = np.load(os.path.join(CACHE, f"{prefix}-{nsplit}x{bits}-kv{kv}.npz"))
    cent = z["cent"]; codes = z["codes"]; R = z["R"]; mu = z["mu"]
    n, _ = codes.shape
    dim = D // nsplit
    Y = np.empty((n, D), np.float32)
    for s in range(nsplit):
        Y[:, s * dim:(s + 1) * dim] = cent[s][codes[:, s]]
    if prefix == "vopq":
        M = R                      # Y = (V-mu) R^T -> X = Y R + mu
    else:
        wp = np.load(os.path.join(CACHE, "whiten.npz"))
        W = wp["W"]
        M = R @ W[kv]              # Y = (K-mu) W^T R^T -> X = Y (R W) + mu
    return Y @ M + mu


def main():
    t0 = time.time()
    krate = tuple(int(x) for x in sys.argv[1].split("x"))
    vrate = tuple(int(x) for x in sys.argv[2].split("x"))
    d = Dump(); outs = np.load(os.path.join(OUT, "refs.npz"))["out"]
    errs = []; sp = []; sq = []
    for kv in range(NKV):
        Kh = decode(kv, "opq", krate, "K")
        Vh = decode(kv, "vopq", vrate, "V")
        e, a, b = eval_proj(d, outs, kv, Kh, Vh)
        errs.append(e); sp.append(a); sq.append(b)
        del Kh, Vh
    B = krate[0] * krate[1] / 8 + vrate[0] * vrate[1] / 8
    summarize(np.concatenate(errs), np.concatenate(sp, 1), np.concatenate(sq, 1),
              f"dense VQ K{krate[0]}x{krate[1]} V{vrate[0]}x{vrate[1]}", B)
    print(f"done {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
