"""Per-KV-head key-fraction allocation at a fixed sketch rate."""
import os, sys, time
import numpy as np
from common import Dump, OUT, relerr, NQ, NKV, D, HEADS
from selector import make_pq_scorer
from eval_sketch import build, CACHE

EVAL_T = list(range(1, NQ, 2))
LAM = 1.4


def run(d, outs, fn, f_list, tag):
    errs = []; unions = []
    for t in EVAL_T:
        n = int(d.valid[t]); idx = d.idx[t, :n]
        q = d.q[t].reshape(NKV, 3, D)
        S = np.empty((NKV, 3, n), np.float32)
        for kv in range(NKV):
            S[kv] = ((d.K[kv, :n] @ q[kv].T) * d.scale +
                     d.bias[t][HEADS[kv]][:, idx].T).T
        m = S.max(axis=2, keepdims=True)
        W = np.exp(S - m)
        sumv = d.V[:, :n].sum(1)
        kbar = d.K[:, :n].mean(1)
        SS = fn(t, n)
        for kv in range(NKV):
            k = max(1, int(np.ceil(f_list[kv] * n)))
            U = np.zeros(n, bool)
            for j3 in range(3):
                U[np.argpartition(-SS[kv, j3], k - 1)[:k]] = True
            idxU = np.flatnonzero(U)
            unions.append(len(idxU) / n)
            for j3 in range(3):
                num = np.zeros(D, np.float32); sumU = np.zeros(D, np.float32); den = 0.0
                for a in range(0, len(idxU), 4096):
                    ii = idxU[a:a + 4096]
                    Vc = np.asarray(d.V[kv, ii, :])
                    wc = W[kv, j3][ii]
                    num += wc @ Vc; sumU += Vc.sum(0); den += wc.sum()
                e = np.exp(d.scale * (q[kv, j3] @ kbar[kv]) +
                           d.bias[t, kv * 3 + j3, 1024] - m[kv, j3, 0])
                num = num + LAM * e * (sumv[kv] - sumU)
                den = den + LAM * e * (n - len(idxU))
                errs.append(relerr(num / den, outs[t, kv, j3]))
    e = np.asarray(errs)
    u = float(np.mean(unions))
    print(f"{tag:<28s} f={np.round(f_list,3)} mean {e.mean()*100:6.3f}% "
          f"p90 {np.percentile(e,90)*100:6.2f}% p99 {np.percentile(e,99)*100:6.2f}% "
          f"worst {e.max()*100:6.2f}% union {u*100:5.2f}% read {u*160:5.2f} B", flush=True)
    return e.mean(), u


def main():
    d = Dump(); outs = np.load(os.path.join(OUT, "refs.npz"))["out"]
    kind, rspec = sys.argv[1].split("-")
    nsplit, bits = (int(x) for x in rspec.split("x"))
    alloc = {kv: (nsplit, bits) for kv in range(NKV)}
    W, Wi, sks, codes, R = build(d, alloc, kind)
    mu = np.stack([np.load(os.path.join(CACHE, f"{kind}-{nsplit}x{bits}-kv{kv}.npz"))["mu"]
                   for kv in range(NKV)])
    fn = make_pq_scorer(d, W, Wi, mu, sks, codes, rots=R)
    cands = {
        "uniform0.04": [0.04] * 8,
        "uniform0.05": [0.05] * 8,
        "A": [0.03, 0.03, 0.02, 0.03, 0.03, 0.07, 0.07, 0.03],
        "B": [0.04, 0.04, 0.03, 0.04, 0.04, 0.08, 0.08, 0.04],
        "C": [0.035, 0.035, 0.025, 0.035, 0.035, 0.075, 0.075, 0.035],
        "D": [0.03, 0.03, 0.02, 0.03, 0.03, 0.09, 0.09, 0.03],
        "E": [0.045, 0.045, 0.035, 0.045, 0.045, 0.07, 0.07, 0.045],
        "F": [0.04, 0.04, 0.03, 0.04, 0.04, 0.065, 0.065, 0.04],
    }
    name = sys.argv[2] if len(sys.argv) > 2 else "uniform0.05"
    run(d, outs, fn, cands[name], f"{kind}-{rspec} {name}")


if __name__ == "__main__":
    main()
