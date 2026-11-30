"""Train one (kv head, rate) sketch in its own process and save it.

Usage: train_one.py <kv> <nsplit> <bits> [opq|pq] [iters]
Saves results/raw/kv-codec/sketch/<kind>-<nsplit>x<bits>-kv<kv>.npz
"""
import os, sys, time, gc
import numpy as np
from common import Dump, OUT, NQ, NKV, D
from selector import whiten_basis, PqSketch

CACHE = os.path.join(OUT, "sketch")
os.makedirs(CACHE, exist_ok=True)


def main():
    kv = int(sys.argv[1]); nsplit = int(sys.argv[2]); bits = int(sys.argv[3])
    kind = sys.argv[4] if len(sys.argv) > 4 else "opq"
    iters = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    tag = f"{kind}-{nsplit}x{bits}-kv{kv}"
    path = os.path.join(CACHE, tag + ".npz")
    if os.path.exists(path):
        print("exists", tag)
        return
    t0 = time.time()
    d = Dump()
    # global whitening (cheap, deterministic)
    wp = os.path.join(CACHE, "whiten.npz")
    if os.path.exists(wp):
        z = np.load(wp); W, Wi = z["W"], z["Wi"]
    else:
        W, Wi = whiten_basis(d, list(range(NQ)))
        np.savez(wp, W=W, Wi=Wi)
    mu = d.K[kv].mean(0).astype(np.float32)
    Xw = (np.asarray(d.K[kv]) - mu) @ W[kv].T
    if kind == "wht":
        from probe import wht
        R = wht(128)
        Yall = Xw @ R.T
        sk = PqSketch(nsplit, bits).fit(Yall, seed=1 + kv)
        hist = []
    elif kind == "opq":
        from opq_test import opq_fit
        rng = np.random.default_rng(0)
        samp = Xw[rng.choice(Xw.shape[0], min(32768, Xw.shape[0]), replace=False)]
        R, sk, hist = opq_fit(samp, nsplit, bits, iters=iters, seed=1 + kv, verbose=True)
        Yall = Xw @ R.T
    else:
        R = np.eye(D, dtype=np.float32)
        sk = PqSketch(nsplit, bits).fit(Xw, seed=1 + kv)
        Yall = Xw
        hist = []
    codes = sk.encode(Yall)
    np.savez_compressed(path, R=R, cent=sk.cent, codes=codes, mu=mu,
                        hist=np.array([float(x) for x in hist], np.float32))
    print(f"saved {tag} {time.time()-t0:.1f}s hist {[round(float(x),3) for x in hist]}")


if __name__ == "__main__":
    main()
