#!/usr/bin/env python
"""Exploratory V containers with a MATCHED residual codebook (CPU, numpy).

The v3_joint container reuses the Gaussian 4-level ratios {+-0.4528, +-1.51}*rms
for the second plane, but that plane codes an already-bounded quantisation
residual.  This script replaces them with a per-coordinate 4-level Lloyd-Max
codebook fitted on the residual (same 2 bits/coord, +4 B/coord of table), and
adds the sparse per-key plane of v3_keyplane.py.

Rows:
  fixed   m=64                      (the v3_joint arm, 48.00 B)  -- reference
  Lloyd   m=64                      (48.03 B)
  Lloyd   m=64 + key plane top 5%   (49.8 B)

Not the arm the brief asked for; a measured follow-up on the same dump/gate.

Usage: python scripts/v3_lm.py [--dump DIR]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oscar_probe as op  # noqa: E402
import v3_joint as vj  # noqa: E402

NH, NKV = op.NH, op.NKV


def build(d, R, m_coord, p_key, mode):
    fi = np.arange(0, d["nmax"], 8)
    out = np.empty((NKV, d["nmax"], 128))
    for h in range(NKV):
        Y = d["V"][h] @ R[h].T
        p = vj.fit_base(Y[fi])
        code, base = vj.encode_base(Y, p)
        res = Y - base
        cols = np.sort(np.argsort(-(res * res).mean(0))[:m_coord])
        if mode == "lloyd":
            lev = op.lloyds_4(res[fi][:, cols])
            add = op.q_lut(res[:, cols], lev)
        else:
            q = vj.fit_plane(res, cols)
            pc, add = vj.encode_plane(res, q)
        rec = base.copy()
        rec[:, cols] += add
        if p_key > 0:
            res3 = Y - rec
            nsel = max(1, int(round(p_key * Y.shape[0])))
            sel = np.argsort(-(res3 * res3).sum(1))[:nsel]
            if mode == "lloyd":
                levk = op.lloyds_4(res3[sel])
                rec[sel] += op.q_lut(res3[sel], levk)
            else:
                mu3 = vj.f16(res3[sel].mean(0))
                rms3 = vj.f16(np.sqrt(((res3[sel] - mu3) ** 2).mean(0)))
                z = (res3[sel] - mu3) / rms3
                big = np.abs(z) > 0.5 * (vj.PLANE_RATIOS[0] + vj.PLANE_RATIOS[1])
                lev = np.where(big, vj.PLANE_RATIOS[1], vj.PLANE_RATIOS[0])
                rec[sel] += mu3 + np.where(z > 0, 1.0, -1.0) * lev * rms3
        out[h] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    args = ap.parse_args()
    d = op.load_dump(args.dump)
    nt = d["nt"]
    dense = op.attn_pass(d, d["K"], d["V"], d["Q"])
    Kq4 = np.stack([op.q_blk32(d["K"][h], 4) for h in range(NKV)])
    Vq4 = np.stack([op.q_blk32(d["V"][h], 4) for h in range(NKV)])
    R = np.stack([vj.f16(op.pca_R(d["V"][h])[0]) for h in range(NKV)])
    base = op.attn_pass(d, Kq4, Vq4, d["Q"])
    m0 = op.metrics(base, dense)
    s0 = vj.summ(m0["err"], m0["cos"])
    print(f"q4 joint: mean {100*s0['mean']:.4f}%  p90 {s0['p90']:.3f}  "
          f"p99 {s0['p99']:.3f}  worst {s0['worst']:.3f} (t{s0['worst_t']},h{s0['worst_h']})")
    outK = op.attn_pass(d, Kq4, d["V"], d["Q"])
    eK = op.metrics(outK, dense)["err"]
    sK = vj.summ(eK, op.metrics(outK, dense)["cos"])
    print(f"K q4 + V exact (V-side floor): mean {100*sK['mean']:.4f}%  p99 {sK['p99']:.3f}  "
          f"worst {sK['worst']:.3f} at (t{sK['worst_t']},h{sK['worst_h']})")

    arms = [("fixed m=64", 64, 0.0, "fixed", 48.00),
            ("Lloyd m=64", 64, 0.0, "lloyd", 48.03),
            ("Lloyd m=64 + key p5", 64, 0.05, "lloyd", 49.80)]
    logs = {"q4": m0["err"],
            "Konly": eK}
    for name, mc, pk, mode, vb in arms:
        V = build(d, R, mc, pk, mode)
        ov = op.attn_pass(d, d["K"], V, d["Q"], R)
        mv = op.metrics(ov, dense)
        sv = vj.summ(mv["err"], mv["cos"])
        oj = op.attn_pass(d, Kq4, V, d["Q"], R)
        mj = op.metrics(oj, dense)
        sj = vj.summ(mj["err"], mj["cos"])
        logs[name] = mj["err"]
        print(f"\n{name}  V {vb:.2f} B  joint {72+vb:.2f} B")
        print(f"  V only: mean {100*sv['mean']:6.3f}%  p99 {sv['p99']:6.3f}  worst {sv['worst']:6.3f}")
        print(f"  JOINT : mean {100*sj['mean']:7.4f}%  cos {sj['cos']:.7f}  p90 {sj['p90']:6.3f}  "
              f"p99 {sj['p99']:6.3f}  worst {sj['worst']:6.3f} (t{sj['worst_t']},h{sj['worst_h']})")
        gate = [("mean", sj["mean"], s0["mean"]), ("p99", sj["p99"], s0["p99"]),
                ("worst", sj["worst"], s0["worst"])]
        print("  gate: " + "  ".join(f"{n} {'PASS' if v <= r else 'FAIL'} "
                                     f"({v if n!='mean' else 100*v:.4f} vs {r if n!='mean' else 100*r:.4f})"
                                     for n, v, r in gate))
        dKv = outK[62, 11] - dense[62, 11]
        dVv = ov[62, 11] - dense[62, 11]
        csv = float(dKv @ dVv / max(np.linalg.norm(dKv) * np.linalg.norm(dVv), 1e-300))
        print(f"  (t62,h11): V-only {100*mv['err'][62,11]:.3f}%  joint {100*mj['err'][62,11]:.3f}%  "
              f"cos(eK,eV) {csv:+.3f}")
    print("\nheld-out split (odd/even query tokens):")
    for name, idx in [("odd", np.arange(1, nt, 2)), ("even", np.arange(0, nt, 2))]:
        for arm in ["q4", "Konly"] + [a[0] for a in arms]:
            s = vj.summ(logs[arm][idx], np.ones_like(logs[arm][idx]), tokens=idx)
            print(f"  {name:<4} {arm:<22} mean {100*s['mean']:7.4f}%  p99 {s['p99']:6.3f}  "
                  f"worst {s['worst']:6.3f} (t{s['worst_t']},h{s['worst_h']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
