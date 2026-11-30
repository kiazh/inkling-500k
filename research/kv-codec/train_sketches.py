"""Train OPQ sketches for every KV head at 8 B and 12 B, then evaluate the pipeline."""
import os, sys, time, gc
import numpy as np
from common import Dump, OUT, NQ, NKV, D
from selector import whiten_basis, PqSketch, eval_pipeline, make_pq_scorer
from opq_test import opq_fit

os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(OUT, "opq")
os.makedirs(CACHE, exist_ok=True)


def build(d, rate, iters=5, sample=32768, seed=0):
    nsplit, bits = rate
    path = os.path.join(CACHE, f"opq-{nsplit}x{bits}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["W"], z["Wi"], z["mu"], z["R"], z["cent"], {kv: z[f"codes{kv}"] for kv in range(NKV)}
    W, Wi = whiten_basis(d, list(range(NQ)))
    mu = np.empty((NKV, D), np.float32)
    R = np.empty((NKV, D, D), np.float32)
    cent = np.empty((NKV, nsplit, 1 << bits, D // nsplit), np.float32)
    codes = {}
    rng = np.random.default_rng(seed)
    for kv in range(NKV):
        t0 = time.time()
        mu[kv] = d.K[kv].mean(0)
        Xw = np.asarray(d.K[kv] - mu[kv]) @ W[kv].T
        samp = Xw[rng.choice(Xw.shape[0], min(sample, Xw.shape[0]), replace=False)]
        rk, sk, hist = opq_fit(samp, nsplit, bits, iters=iters, seed=seed + kv, verbose=False)
        R[kv] = rk
        Yall = Xw @ rk.T
        codes[kv] = sk.encode(Yall)
        cent[kv] = sk.cent
        print(f"  kv{kv} {nsplit}x{bits} {time.time()-t0:.1f}s  hist {[round(h,3) for h in hist]}", flush=True)
        del Xw, Yall
        gc.collect()
    save = dict(W=W, Wi=Wi, mu=mu, R=R, cent=cent)
    for kv in range(NKV):
        save[f"codes{kv}"] = codes[kv]
    np.savez_compressed(path, **save)
    return W, Wi, mu, R, cent, codes


def main():
    t0 = time.time()
    d = Dump(); z = np.load(os.path.join(OUT, "refs.npz")); outs = z["out"]
    print(f"loaded {time.time()-t0:.1f}s", flush=True)
    rates = [(8, 8), (16, 6)]
    if len(sys.argv) > 1:
        rates = [tuple(int(x) for x in a.split("x")) for a in sys.argv[1:]]
    for rate in rates:
        print(f"\n=== OPQ {rate[0]}x{rate[1]} = {rate[0]*rate[1]/8:.0f} B/key ===", flush=True)
        W, Wi, mu, R, cent, codes = build(d, rate)
        sks = []
        for kv in range(NKV):
            s = PqSketch(rate[0], rate[1]); s.cent = cent[kv]; sks.append(s)
        fn = make_pq_scorer(d, W, Wi, mu, sks, codes, rots=R)
        r1 = eval_pipeline(d, outs, fn, f"opq{rate[0]}x{rate[1]}", fs=(0.05, 0.10), tail=False)
        r2 = eval_pipeline(d, outs, fn, f"opq{rate[0]}x{rate[1]}+tail", fs=(0.03, 0.04, 0.05, 0.06, 0.08), tail=True)
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
