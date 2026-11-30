"""Train one K sketch with whitening fit on even queries only (held-out check).

Usage: train_one_ho.py <kv> <nsplit> <bits> <iters>
Saves sketch/ho-opq-<nsplit>x<bits>-kv<kv>.npz and sketch/whiten-even.npz.
"""
import os, sys, time
import numpy as np
from common import Dump, OUT, NQ, D
from selector import whiten_basis, PqSketch

CACHE = os.path.join(OUT, "sketch")
os.makedirs(CACHE, exist_ok=True)

kv = int(sys.argv[1]); nsplit = int(sys.argv[2]); bits = int(sys.argv[3])
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 5
tag = f"ho-opq-{nsplit}x{bits}-kv{kv}"
path = os.path.join(CACHE, tag + ".npz")
if os.path.exists(path):
    print("exists", tag); raise SystemExit
t0 = time.time()
d = Dump()
wp = os.path.join(CACHE, "whiten-even.npz")
if os.path.exists(wp):
    z = np.load(wp); W, Wi = z["W"], z["Wi"]
else:
    W, Wi = whiten_basis(d, list(range(0, NQ, 2)))
    np.savez(wp, W=W, Wi=Wi)
mu = d.K[kv].mean(0).astype(np.float32)
Xw = (np.asarray(d.K[kv]) - mu) @ W[kv].T
from opq_test import opq_fit
rng = np.random.default_rng(0)
samp = Xw[rng.choice(Xw.shape[0], min(32768, Xw.shape[0]), replace=False)]
R, sk, hist = opq_fit(samp, nsplit, bits, iters=iters, seed=1 + kv, verbose=False)
codes = sk.encode(Xw @ R.T)
np.savez_compressed(path, R=R, cent=sk.cent, codes=codes, mu=mu)
print(f"saved {tag} {time.time()-t0:.1f}s hist {[round(float(x),3) for x in hist]}")
