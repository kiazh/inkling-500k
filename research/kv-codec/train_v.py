"""Train one V head with OPQ (identity init, mean removed) in its own process."""
import os, sys, time
import numpy as np
from common import Dump, OUT, NKV, D
from selector import PqSketch
from opq_test import opq_fit

CACHE = os.path.join(OUT, "sketch")
os.makedirs(CACHE, exist_ok=True)

kv = int(sys.argv[1]); nsplit = int(sys.argv[2]); bits = int(sys.argv[3])
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 5
tag = f"vopq-{nsplit}x{bits}-kv{kv}"
path = os.path.join(CACHE, tag + ".npz")
if os.path.exists(path):
    print("exists", tag); raise SystemExit
t0 = time.time()
d = Dump()
mu = d.V[kv].mean(0).astype(np.float32)
Xc = np.asarray(d.V[kv]) - mu
rng = np.random.default_rng(0)
samp = Xc[rng.choice(Xc.shape[0], min(32768, Xc.shape[0]), replace=False)]
R, sk, hist = opq_fit(samp, nsplit, bits, iters=iters, seed=1 + kv, verbose=False)
codes = sk.encode(Xc @ R.T)
np.savez_compressed(path, R=R, cent=sk.cent, codes=codes, mu=mu)
print(f"saved {tag} {time.time()-t0:.1f}s hist {[round(float(x),3) for x in hist]}")
