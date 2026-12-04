#!/usr/bin/env python
"""Can the engine's q4 cache calibrate a container that is written from f32 V?

The 500K checkpoint stores only q4 V.  Three arms on the same dump:

  exact-fit   : fit and encode the exact f16 V            (the 7.042 probe arm)
  q4-fit      : fit and encode the q4-dequant V           (post-hoc converter)
  q4-cal/exact: fit R/tables/selection from the q4 V, but encode the EXACT V

The third is what a v3 prefill can do if the side data is fitted from an
existing q4 checkpoint (or a short calibration pass) before the f32 V rows are
written.  It never recovers the q4 error; it only uses q4 for the basis / tables
/ selection threshold.

Usage: python scripts/v3_q4src.py [--dump DIR]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oscar_probe as op  # noqa: E402
import v3_joint as vj  # noqa: E402
import v3_lm as lm  # noqa: E402

NH, NKV = op.NH, op.NKV
PK = 0.05


def recon_rel(Vhat_rot, R, Vexact):
    """Vhat is in the R basis; un-rotate before comparing."""
    num = den = 0.0
    for h in range(NKV):
        v = Vhat_rot[h] @ R[h]
        num += float(((v - Vexact[h]) ** 2).sum())
        den += float((Vexact[h] ** 2).sum())
    return float(np.sqrt(num / max(den, 1e-300)))


def encode_exact_with_q4_side(d, Vq4, R, fit_idx):
    """Fit every table on Vq4, then encode the exact V rows with those tables."""
    out = np.empty((NKV, d["nmax"], 128))
    for h in range(NKV):
        Yq = Vq4[h] @ R[h].T
        p = vj.fit_base(Yq[fit_idx])
        codeq, baseq = vj.encode_base(Yq, p)
        resq = Yq - baseq
        cols = np.sort(np.argsort(-(resq * resq).mean(0))[:64])
        levq = op.lloyds_4(resq[fit_idx][:, cols])
        addq = op.q_lut(resq[:, cols], levq)
        recq = baseq.copy()
        recq[:, cols] += addq
        res3q = Yq - recq
        nsel = max(1, int(round(PK * Yq.shape[0])))
        thr = np.sort((res3q * res3q).sum(1))[-nsel]
        levk = op.lloyds_4(res3q[np.argsort(-(res3q * res3q).sum(1))[:nsel]])

        # encode the exact V with the q4-fitted tables
        Y = d["V"][h] @ R[h].T
        code, base = vj.encode_base(Y, p)
        res = Y - base
        add = np.zeros_like(res)
        # plane code: nearest of the q4-fitted 4 levels, per selected coord
        D2 = (res[:, cols][:, :, None] - levq.T[None, :, :]) ** 2
        k = D2.argmin(2)
        add[:, cols] = np.take_along_axis(np.repeat(levq.T[None], Y.shape[0], 0), k[:, :, None], 2)[:, :, 0]
        rec = base + add
        res3 = Y - rec
        sel = np.argsort(-(res3 * res3).sum(1))
        sel = sel[(res3[sel] * res3[sel]).sum(1) >= thr]
        rec[sel] += op.q_lut(res3[sel], levk)
        out[h] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    args = ap.parse_args()
    d = op.load_dump(args.dump)
    dense = op.attn_pass(d, d["K"], d["V"], d["Q"])
    Kq4 = np.stack([op.q_blk32(d["K"][h], 4) for h in range(NKV)])
    Vq4 = np.stack([op.q_blk32(d["V"][h], 4) for h in range(NKV)])
    base = op.attn_pass(d, Kq4, Vq4, d["Q"])
    m0 = op.metrics(base, dense)
    s0 = vj.summ(m0["err"], m0["cos"])
    print(f"q4 joint: mean {100*s0['mean']:.4f}%  p99 {s0['p99']:.3f}  "
          f"worst {s0['worst']:.3f} (t{s0['worst_t']},h{s0['worst_h']})")
    fit_idx = np.arange(0, d["nmax"], 8)

    Rq = np.stack([vj.f16(op.pca_R(Vq4[h])[0]) for h in range(NKV)])
    Re = np.stack([vj.f16(op.pca_R(d["V"][h])[0]) for h in range(NKV)])

    arms = []
    # exact fit + exact encode (the probe arm; v3_lm.build uses d["V"])
    Ve = lm.build(d, Re, 64, PK, "lloyd")
    arms.append(("exact-fit / exact", Re, Ve))
    # q4 fit + q4 encode
    dq = dict(d); dq["V"] = Vq4
    Vq3 = lm.build(dq, Rq, 64, PK, "lloyd")
    arms.append(("q4-fit / q4", Rq, Vq3))
    # q4 fit + exact encode
    Vqe = encode_exact_with_q4_side(d, Vq4, Rq, fit_idx)
    arms.append(("q4-cal / exact", Rq, Vqe))

    for name, R, Vrot in arms:
        ov = op.attn_pass(d, d["K"], Vrot, d["Q"], R)
        mv = op.metrics(ov, dense)
        sv = vj.summ(mv["err"], mv["cos"])
        oj = op.attn_pass(d, Kq4, Vrot, d["Q"], R)
        mj = op.metrics(oj, dense)
        sj = vj.summ(mj["err"], mj["cos"])
        print(f"\n{name}")
        print(f"  V recon rel vs exact {recon_rel(Vrot, R, d['V']):.4f}")
        print(f"  V only : mean {100*sv['mean']:6.3f}%  p99 {sv['p99']:6.3f}  worst {sv['worst']:6.3f}")
        print(f"  JOINT  : mean {100*sj['mean']:7.4f}%  cos {sj['cos']:.7f}  p90 {sj['p90']:6.3f}  "
              f"p99 {sj['p99']:6.3f}  worst {sj['worst']:6.3f} (t{sj['worst_t']},h{sj['worst_h']})")
        gate = [("mean", sj["mean"], s0["mean"]), ("p99", sj["p99"], s0["p99"]),
                ("worst", sj["worst"], s0["worst"])]
        print("  gate: " + "  ".join(f"{n} {'PASS' if v <= r else 'FAIL'}" for n, v, r in gate))
        print(f"  (t62,h11): V-only {100*mv['err'][62,11]:.3f}%  joint {100*mj['err'][62,11]:.3f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
