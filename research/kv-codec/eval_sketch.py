"""Evaluate saved per-head sketches (uniform or mixed allocation)."""
import os, sys, time
import numpy as np
from common import Dump, OUT, NQ, NKV, D
from selector import PqSketch, eval_pipeline, make_pq_scorer

CACHE = os.path.join(OUT, "sketch")


def load_head(rate, kv, kind="opq"):
    nsplit, bits = rate
    z = np.load(os.path.join(CACHE, f"{kind}-{nsplit}x{bits}-kv{kv}.npz"))
    s = PqSketch(nsplit, bits); s.cent = z["cent"]
    return z["R"], s, z["codes"], z["mu"]


def build(d, alloc, kind="opq"):
    """alloc: dict kv -> (nsplit,bits). Other heads reuse the first rate present."""
    z = np.load(os.path.join(CACHE, "whiten.npz")); W, Wi = z["W"], z["Wi"]
    sks = []; codes = {}; R = {}
    for kv in range(NKV):
        r, s, c, mu = load_head(alloc[kv], kv, kind)
        R[kv] = r; sks.append(s); codes[kv] = c
    return W, Wi, sks, codes, R


def main():
    t0 = time.time()
    d = Dump(); outs = np.load(os.path.join(OUT, "refs.npz"))["out"]
    # uniform rates from argv, default both
    specs = sys.argv[1:] or ["opq-8x8", "opq-16x6"]
    for spec in specs:
        kind, rspec = spec.split("-")
        nsplit, bits = (int(x) for x in rspec.split("x"))
        alloc = {kv: (nsplit, bits) for kv in range(NKV)}
        W, Wi, sks, codes, R = build(d, alloc, kind)
        mu = np.stack([np.load(os.path.join(CACHE, f"{kind}-{nsplit}x{bits}-kv{kv}.npz"))["mu"]
                       for kv in range(NKV)])
        fn = make_pq_scorer(d, W, Wi, mu, sks, codes, rots=R)
        print(f"\n=== {kind} {nsplit}x{bits} = {nsplit*bits/8:.0f} B uniform ===", flush=True)
        eval_pipeline(d, outs, fn, f"{spec}", fs=(0.04, 0.05), tail=False)
        eval_pipeline(d, outs, fn, f"{spec}+tail", fs=(0.03, 0.04, 0.05), tail=True)
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
