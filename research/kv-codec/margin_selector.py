"""Decision-margin gate for selector sketches (plan-50 gate 1).

For each (query, kv head): p = exact dense attention, q = union attention over
the selected set (renormalized, tail excluded). Reports entropy, top-10 mass,
maxprob and top1-top2 relative to dense, plus the margin loss.
"""
import os, sys, time
import numpy as np
from common import Dump, OUT, NQ, NKV, D, HEADS
from selector import make_pq_scorer
from eval_sketch import build, CACHE
from gguf_svd import margin_stats

EVAL_T = list(range(1, NQ, 2))


def run(d, fn, f_list, tag):
    ep = []; eq = []
    for t in EVAL_T:
        n = int(d.valid[t]); idx = d.idx[t, :n]
        q = d.q[t].reshape(NKV, 3, D)
        S = np.empty((NKV, 3, n), np.float32)
        for kv in range(NKV):
            S[kv] = ((d.K[kv, :n] @ q[kv].T) * d.scale +
                     d.bias[t][HEADS[kv]][:, idx].T).T
        W = np.exp(S - S.max(axis=2, keepdims=True))
        SS = S if fn is None else fn(t, n)
        for kv in range(NKV):
            k = max(1, int(np.ceil(f_list[kv] * n)))
            U = np.zeros(n, bool)
            for j3 in range(3):
                U[np.argpartition(-SS[kv, j3], k - 1)[:k]] = True
            for j3 in range(3):
                pu = W[kv, j3] / W[kv, j3].sum()
                qu = np.zeros(n, np.float32)
                qu[U] = W[kv, j3][U] / W[kv, j3][U].sum()
                ep.append(np.array(margin_stats(pu[:, None])).ravel())
                eq.append(np.array(margin_stats(qu[:, None])).ravel())
    ep = np.array(ep); eq = np.array(eq)
    # columns: H, top10, maxp, margin
    mp = ep.mean(0); mq = eq.mean(0)
    dH = (mq[0] - mp[0]) / mp[0] * 100
    dT = (mq[1] - mp[1]) / mp[1] * 100
    dM = (mq[2] - mp[2]) / mp[2] * 100
    loss = (mp[3] - mq[3]) / mp[3] * 100
    print(f"{tag:<30s} entropy {mp[0]:.3f}->{mq[0]:.3f} ({dH:+.2f}%)  "
          f"top10 {mp[1]:.4f}->{mq[1]:.4f} ({dT:+.2f}%)  "
          f"maxp {mp[2]:.5f}->{mq[2]:.5f} ({dM:+.2f}%)  "
          f"top1-top2 {mp[3]:.5f}->{mq[3]:.5f}  MARGIN LOSS {loss:+.2f}%", flush=True)


def main():
    d = Dump()
    specs = sys.argv[1:] or ["exact", "pq-8x8"]
    for spec in specs:
        if spec == "exact":
            fn = None
            for f in (0.05, 0.04):
                run(d, fn, [f] * 8, f"exact f={f}")
            continue
        kind, rspec = spec.split("-")
        nsplit, bits = (int(x) for x in rspec.split("x"))
        alloc = {kv: (nsplit, bits) for kv in range(NKV)}
        W, Wi, sks, codes, R = build(d, alloc, kind)
        mu = np.stack([np.load(os.path.join(CACHE, f"{kind}-{nsplit}x{bits}-kv{kv}.npz"))["mu"]
                       for kv in range(NKV)])
        fn = make_pq_scorer(d, W, Wi, mu, sks, codes, rots=R)
        for f in ((0.05,) if spec.endswith("8x4") else (0.05, 0.04)):
            run(d, fn, [f] * 8, f"{spec} f={f}")


if __name__ == "__main__":
    main()
