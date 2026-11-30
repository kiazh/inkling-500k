"""One config of the selector frontier, odd queries, appended to CSV.

Usage: frontier.py <kind>-<nsplit>x<bits>     e.g. opq-8x8, pq-8x4, exact
"""
import os, sys, time, csv
import numpy as np
from common import Dump, OUT, NQ, NKV, D
from selector import eval_pipeline, make_pq_scorer, PqSketch
from eval_sketch import build, CACHE

CSV = os.path.join(OUT, "frontier.csv")
EVAL_T = list(range(1, NQ, 2))
BW_SCAN = 2.02 / 8.0          # ms per B/key, pq88w measured 2.02 ms at 8 B
BW_KV = 233.0                 # GB/s, refine accounting
DENSE_GB = 5.12               # GB/token at 500k, 160 B/key x 64


def main():
    spec = sys.argv[1]
    t0 = time.time()
    d = Dump(); outs = np.load(os.path.join(OUT, "refs.npz"))["out"]
    if spec == "exact":
        fn = None
    else:
        kind, rspec = spec.split("-")
        nsplit, bits = (int(x) for x in rspec.split("x"))
        alloc = {kv: (nsplit, bits) for kv in range(NKV)}
        W, Wi, sks, codes, R = build(d, alloc, kind)
        mu = np.stack([np.load(os.path.join(CACHE, f"{kind}-{nsplit}x{bits}-kv{kv}.npz"))["mu"]
                       for kv in range(NKV)])
        fn = make_pq_scorer(d, W, Wi, mu, sks, codes, rots=R)
    print(f"=== {spec} ===", flush=True)
    rows = []
    for tail in (False, True):
        fs = (0.03, 0.04, 0.05) if tail else (0.04, 0.05, 0.06)
        res = eval_pipeline(d, outs, fn, f"{spec}{'+tail' if tail else ''}", fs=fs,
                            tail=tail, tlist=EVAL_T)
        for r in res:
            skB = 0.0 if spec == "exact" else (float(rspec.split("x")[0]) * float(rspec.split("x")[1]) / 8.0)
            readB = r["union"] * 160.0
            scan_ms = skB * BW_SCAN
            read_ms = r["union"] * DENSE_GB / BW_KV * 1000.0
            rows.append(dict(spec=spec, tail=int(tail), f=r["f"], mean=r["mean"],
                             p90=r["p90"], p99=r["p99"], worst=r["worst"], union=r["union"],
                             sketchB=skB, readB=readB, totalB=skB + readB,
                             scan_ms=scan_ms, read_ms=read_ms, total_ms=scan_ms + read_ms,
                             n=r["n"]))
    new = not os.path.exists(CSV)
    with open(CSV, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
