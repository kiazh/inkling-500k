#!/usr/bin/env python
"""Mechanism diagnostics for the v3 joint report (CPU, numpy).

1. The report-comparable white-noise ratio (uniform per-key MSE), to connect with
   oscar report section 4.4.
2. The correlation between the K q4 error vector and the V-only error vector,
   overall and on the q4 tail, for V q4 / V mixed m=64 / V mixed + key plane.
3. Per-key error concentration at the tail points.

Usage: python scripts/v3_diag.py [--dump DIR]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oscar_probe as op  # noqa: E402
import v3_joint as vj  # noqa: E402
import v3_keyplane as vk  # noqa: E402

NH, NKV = op.NH, op.NKV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    args = ap.parse_args()
    d = op.load_dump(args.dump)
    nt, nmax = d["nt"], d["nmax"]
    fi = np.arange(0, nmax, 8)
    dense = op.attn_pass(d, d["K"], d["V"], d["Q"])
    Kq4 = np.stack([op.q_blk32(d["K"][h], 4) for h in range(NKV)])
    Vq4 = np.stack([op.q_blk32(d["V"][h], 4) for h in range(NKV)])
    R = np.stack([vj.f16(op.pca_R(d["V"][h])[0]) for h in range(NKV)])
    Vm = np.stack([vj.encode_v(d["V"][h], 64, fi, R[h])[0] for h in range(NKV)])
    Vk = np.stack([vk.encode_v_key(d["V"][h], 64, 0.05, fi, R[h], "key")[0] for h in range(NKV)])
    W = op.weights(d, Kq4)
    outK = op.attn_pass(d, Kq4, d["V"], d["Q"])
    outJ = op.attn_pass(d, Kq4, Vq4, d["Q"])
    eJ = op.metrics(outJ, dense)["err"]
    eK = op.metrics(outK, dense)["err"]
    flat = eJ.ravel()
    order = np.argsort(-flat)
    n1 = max(1, int(round(0.01 * flat.size)))
    top2 = np.zeros((nt, NH), bool)
    top2[order[:n1] // NH, order[:n1] % NH] = True
    dK = outK - dense
    na = np.sqrt((dK ** 2).sum(-1))
    print(f"q4 joint tail = top {n1} of {flat.size} (t,h) pairs")
    print(f"K q4 + V exact: mean {100*eK.mean():.4f}%  tail mean {100*eK[top2].mean():.3f}%  "
          f"worst {100*eK.max():.3f}% (t{int(eK.ravel().argmax()//NH)},h{int(eK.ravel().argmax()%NH)})")
    print("\narm                       joint     tail-mean  cos(eK,eV_only): all / tail / rest   "
          "white(all)  tail-err-share")
    results = {}
    for name, (V, Vout) in [("V q4 (72 B)", (Vq4, None)),
                            ("V mixed m=64 (48 B)", (Vm, R)),
                            ("V m=64 + key p5 (49.8 B)", (Vk, R))]:
        outV = op.attn_pass(d, d["K"], V, d["Q"], Vout)      # K exact
        outJV = op.attn_pass(d, Kq4, V, d["Q"], Vout)        # joint
        dV = outV - dense
        eA = op.metrics(outJV, dense)["err"]
        nb = np.sqrt((dV ** 2).sum(-1))
        cs = (dK * dV).sum(-1) / np.maximum(na * nb, 1e-300)
        white = 0.0
        for kv in range(NKV):
            Vh = V[kv] @ R[kv] if Vout is not None else V[kv]
            dv = Vh - d["V"][kv]
            mse = float((dv * dv).mean())
            for j3 in range(3):
                white += float((W[:, kv * 3 + j3, :] ** 2).sum()) * mse
        num = float((dV ** 2).sum())
        results[name] = (V, Vout, dV)
        print(f"  {name:<23} {100*eA.mean():7.4f}%  {100*eA[top2].mean():8.3f}%  "
              f"{cs.mean():+.3f} / {cs[top2].mean():+.3f} / {cs[~top2].mean():+.3f}   "
              f"{num/max(white,1e-300):10.1f}x  {float((dV[top2]**2).sum())/num:.3f}")
    print("\nper-key concentration at the q4 tail (top 1%): share of the point's V error energy")
    resn = {}
    for name, (V, Vout, dV) in results.items():
        sh = []
        for p in order[:n1]:
            t, h = int(p // NH), int(p % NH)
            kv = h // 3
            Vh = V[kv] @ R[kv] if Vout is not None else V[kv]
            dvk = Vh - d["V"][kv]
            w = W[t, h]
            c = (w * w) * (dvk * dvk).sum(1)
            sh.append(float(c.max() / max(c.sum(), 1e-300)))
        print(f"  {name:<23} top-1 key share: median {np.median(sh):.3f}  "
              f"p90 {np.percentile(sh,90):.3f}  max {max(sh):.3f}")
    print("\nkeys carrying the most V error energy at the 10 worst q4 points (V mixed m=64):")
    resn = ((Vm - np.stack([d["V"][k] @ R[k].T for k in range(NKV)])) ** 2).sum(2)
    for p in order[:10]:
        t, h = int(p // NH), int(p % NH)
        kv = h // 3
        dv = Vm[kv] - d["V"][kv] @ R[kv].T
        w = W[t, h]
        c = (w * w) * (dv * dv).sum(1)
        j = int(c.argmax())
        rank = int((resn[kv] > resn[kv, j]).sum())
        print(f"  (t{t:2d},h{h:2d}) q4 {100*flat[p]:6.2f}%  key {j:5d}  w {w[j]:.4f}  "
              f"share {c[j]/c.sum():.3f}  res-norm rank {rank:5d} ({100*rank/nmax:.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
