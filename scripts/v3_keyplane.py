#!/usr/bin/env python
"""Exploratory follow-up to v3_joint.py: V base 2-bit + coordinate plane + a
SPARSE PER-KEY 2-bit plane on the top-p fraction of keys by residual norm.

Why: in the joint K q4 + V mixed arm the mean passes but the tail fails, and the
per-key decomposition shows 83-96 % of the V error energy at the worst points sits
on ONE key (key 0, residual-norm rank 11).  A coordinate plane cannot fix that;
a per-key plane can.  Two codebooks are measured: per-coordinate (mu_d, rms_d) and
one f16 scale per key.

This is NOT the arm the brief asked for.  It is the next representation, measured
on the same dump and the same gate, reported separately.

Usage: python scripts/v3_keyplane.py [--dump DIR] [--out DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oscar_probe as op  # noqa: E402
import v3_joint as vj  # noqa: E402

NH, NKV, NQ = op.NH, op.NKV, op.NQ
BYTES_K_Q4 = 72.0


def encode_v_key(Vh, m_coord, p_key, fit_idx, R, mode="coord"):
    """base 2-bit + coordinate plane (m coords) + per-key plane on top-p keys."""
    Y = Vh @ R.T
    p = vj.fit_base(Y[fit_idx])
    code, base = vj.encode_base(Y, p)
    res = Y - base
    imp = (res * res).mean(0)
    cols = np.sort(np.argsort(-imp)[:m_coord])
    q = vj.fit_plane(res, cols)
    pcode, prec = vj.encode_plane(res, q)
    rec = base.copy()
    rec[:, cols] += prec
    res3 = Y - rec
    nsel = max(1, int(round(p_key * Y.shape[0])))
    sel = np.argsort(-(res3 * res3).sum(1))[:nsel]
    if mode == "coord":
        mu3 = vj.f16(res3[sel].mean(0))
        rms3 = vj.f16(np.sqrt(((res3[sel] - mu3) ** 2).mean(0)))
        z = (res3[sel] - mu3) / rms3
        bytes_scale = 0.0
    else:  # one f16 rms per selected key
        mu3 = 0.0
        rms3 = vj.f16(np.sqrt((res3[sel] ** 2).mean(1)))  # (nsel,)
        z = res3[sel] / rms3[:, None]
        bytes_scale = 2.0 * p_key
    big = np.abs(z) > 0.5 * (vj.PLANE_RATIOS[0] + vj.PLANE_RATIOS[1])
    lev = np.where(big, vj.PLANE_RATIOS[1], vj.PLANE_RATIOS[0])
    pos = z > 0
    kc = (pos.astype(np.uint8) << 1) | big.astype(np.uint8)
    add = np.zeros_like(Y)
    if mode == "coord":
        add[sel] = mu3 + np.where(pos, 1.0, -1.0) * lev * rms3
    else:
        add[sel] = np.where(pos, 1.0, -1.0) * lev * rms3[:, None]
    # container round-trip: pack/unpack and decode from the f16 table alone
    kc2 = vj.unpack2(vj.pack2(kc), 128)
    assert np.array_equal(kc2, kc)
    add2 = np.zeros_like(Y)
    pos2 = (kc2 >> 1).astype(bool)
    lev2 = np.where((kc2 & 1).astype(bool), vj.PLANE_RATIOS[1], vj.PLANE_RATIOS[0])
    if mode == "coord":
        add2[sel] = mu3 + np.where(pos2, 1.0, -1.0) * lev2 * rms3
    else:
        add2[sel] = np.where(pos2, 1.0, -1.0) * lev2 * rms3[:, None]
    rec = rec + add
    info = dict(
        bytes_base=32.0, bytes_coord=m_coord / 4.0, bytes_key=p_key * 32.0,
        bytes_scale=bytes_scale, bytes_index=min(4.0 * p_key, 0.125),
        nsel=nsel, rec_error=float(np.abs(add - add2).max()),
        res_share=float(1.0 - ((Y - rec) ** 2).sum() / max((res3 ** 2).sum(), 1e-300)),
    )
    return rec, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    ap.add_argument("--out", default="results/raw/v3-joint")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    d = op.load_dump(args.dump)
    nt, nmax = d["nt"], d["nmax"]
    fit_idx = np.arange(0, nmax, 8)
    dense = op.attn_pass(d, d["K"], d["V"], d["Q"])
    Kq4 = np.stack([op.q_blk32(d["K"][h], 4) for h in range(NKV)])
    Vq4 = np.stack([op.q_blk32(d["V"][h], 4) for h in range(NKV)])
    base = op.attn_pass(d, Kq4, Vq4, d["Q"])
    m0 = op.metrics(base, dense); e0, c0 = m0["err"], m0["cos"]
    s0 = vj.summ(e0, c0)
    print(f"dump nt={nt} nmax={nmax}  joint q4 reference: mean {100*s0['mean']:.4f}%  "
          f"p99 {s0['p99']:.3f}  worst {s0['worst']:.3f} (t{s0['worst_t']},h{s0['worst_h']})")
    outK = op.attn_pass(d, Kq4, d["V"], d["Q"])
    sK = vj.summ(op.metrics(outK, dense)["err"], op.metrics(outK, dense)["cos"])
    print(f"K q4 + V EXACT: mean {100*sK['mean']:.4f}%  p99 {sK['p99']:.3f}  "
          f"worst {sK['worst']:.3f} (t{sK['worst_t']},h{sK['worst_h']})  "
          f"<- no V codec can beat this at the worst point unless it cancels K")
    R = np.stack([vj.f16(op.pca_R(d["V"][h])[0]) for h in range(NKV)])

    rows = []
    errs = {"q4": e0, "Konly": op.metrics(outK, dense)["err"]}
    print("\n== V base 2b + coordinate plane m + sparse per-key plane top-p ==")
    for mode in ("coord", "key"):
        for m_coord in (32, 64):
            for p_key in (0.01, 0.02, 0.05):
                Vrot = np.empty((NKV, nmax, NQ))
                infos = []
                for h in range(NKV):
                    rec, info = encode_v_key(d["V"][h], m_coord, p_key, fit_idx, R[h], mode)
                    Vrot[h] = rec
                    infos.append(info)
                outv = op.attn_pass(d, d["K"], Vrot, d["Q"], R)
                mv = op.metrics(outv, dense); ev, cv = mv["err"], mv["cos"]
                sv = vj.summ(ev, cv)
                outj = op.attn_pass(d, Kq4, Vrot, d["Q"], R)
                mj = op.metrics(outj, dense); ej, cj = mj["err"], mj["cos"]
                sj = vj.summ(ej, cj)
                vb = 32.0 + m_coord / 4.0 + p_key * 32.0 + infos[0]["bytes_scale"] + infos[0]["bytes_index"]
                tag = f"{mode} m={m_coord} p={p_key:.0%}"
                sj.update(label=tag, k_bytes=BYTES_K_Q4, v_bytes=vb, tot=BYTES_K_Q4 + vb)
                rows.append(sj)
                errs[f"{mode}{m_coord}p{int(100*p_key)}"] = ej
                gate = sj["mean"] <= s0["mean"] and sj["p99"] <= s0["p99"] and sj["worst"] <= s0["worst"]
                print(f"  {mode:<5} m={m_coord:2d} p={100*p_key:4.1f}%  keys {infos[0]['nsel']:4d}  "
                      f"Vonly {100*sv['mean']:6.3f}%/{sv['worst']:6.2f}  "
                      f"JOINT mean {100*sj['mean']:7.4f}%  p90 {sj['p90']:6.3f}  p99 {sj['p99']:6.3f}  "
                      f"worst {sj['worst']:6.3f} (t{sj['worst_t']},h{sj['worst_h']})  "
                      f"{vb:5.2f} B  {'PASS' if gate else 'fail'}  [{time.time()-t0:.0f}s]")
    print("\n== tail points (q4 joint top-10) ==")
    flat = e0.ravel()
    top = np.argsort(-flat)[:10]
    keys = [f"coord64p{i}" for i in (1, 2, 5)] + [f"key64p{i}" for i in (1, 2, 5)]
    print("   (t,h)  q4     " + " ".join(f"{k:>9}" for k in keys))
    for pp in top:
        t, h = int(pp // NH), int(pp % NH)
        print(f"  ({t:2d},{h:2d}) {100*flat[pp]:6.2f} " +
              " ".join(f"{100*errs[k][t,h]:9.2f}" for k in keys))
    print("\nheld-out split (odd/even query tokens):")
    for name, idx in (("odd", np.arange(1, nt, 2)), ("even", np.arange(0, nt, 2))):
        for k in ["q4", "Konly"] + keys:
            s = vj.summ(errs[k][idx], np.ones_like(errs[k][idx]), tokens=idx)
            print(f"  {name:<4} {k:<10} mean {100*s['mean']:7.4f}%  p99 {s['p99']:6.3f}  "
                  f"worst {s['worst']:6.3f} (t{s['worst_t']},h{s['worst_h']})")
    with open(os.path.join(args.out, "v3-keyplane.json"), "w") as fh:
        json.dump(rows, fh, indent=1, default=float)
    print(f"\ntotal {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
