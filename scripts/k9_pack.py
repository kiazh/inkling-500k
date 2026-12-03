#!/usr/bin/env python
"""K9 container pack/unpack verifier (CPU, numpy only).

Container under test (the 97.26 B/key cell of docs/kwriter.md 11.4):

  K base   48.000 B/key/head  per-channel variable-width codes (0-5 bit,
                              widths 407/399/376/387/417/339/392/355 per head,
                              packed as one 3072-bit little-endian stream/key)
  K levels  0.194 B/key/head  per-channel f16 Lloyd levels, flat with offsets
  K sketch  8.000 B/key/head  32 x 2-bit RaBitQ codes on the top-32 query dims
  K norm    1.000 B/key/head  u8 residual norm (one f32 scale per layer/head)
  V        40.063 B/key/head  the 33233222 arm (loaded; packed by the V40 work)
  -------  ----------------
  total    97.257 B/key/head  (the gate's 97.26 B)

The verifier packs the codes/levels/sketch into byte buffers, then decodes only
from those buffers and runs the exact attention pass. The sketch estimator is
linear in q, so the read is K_eff = Kb + U32 S^T (n y2) and the ordinary
attention applies (the 32 MACs/score are that dot).

Usage:
  python scripts/k9_pack.py [--dump DIR] [--out results/raw/k97]
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kwriter_probe import Probe, fit_lev, code_of, u_of, pct, NKV, NQ  # noqa: E402

ALPHA = [0.3, 0.1, 0.3, 0.1, 0.1, 0.1, 0.5, 0.1]   # even-fit, docs/kwriter.md 11
BITS = 384                                          # per head, 48 B
VB = 40.063                                         # V 33233222, per head
POW = (1 << np.arange(8)).astype(np.int32)


def f16(x):
    return x.astype(np.float16).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    ap.add_argument("--out", default="results/raw/k97")
    ap.add_argument("--varm", default="results/raw/kwriter/v25_33233222.npz")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    pr = Probe(args.dump)
    even = (np.arange(pr.nt) % 2) == 0
    odd = ~even
    nmax = pr.nmax
    print(f"dump il=5 nt={pr.nt} keys={nmax} scale={float(pr.scale):.10f}  [{time.time()-t0:.1f}s]",
          flush=True)

    # ---------------------------------------------------------------- base map
    Ms, Cs, Ps, U32 = {}, {}, {}, {}
    for h in range(NKV):
        Ms[h] = pr.metric(h, pr.weights_h(h), tok=even)
        X = pr.K[h].astype(np.float64)
        Xc = X - X.mean(0)
        C = (Xc.T @ Xc) / X.shape[0]
        Cs[h] = C / np.trace(C)
        S = Cs[h] + ALPHA[h] * Ms[h]
        lam, U = np.linalg.eigh(0.5 * (S + S.T))
        Ps[h] = U.T.astype(np.float32)
        lam2, U2 = np.linalg.eigh(0.5 * (Ms[h] + Ms[h].T))
        U32[h] = f16(U2[:, -32:])                       # container: f16 basis
    print(f"maps  [{time.time()-t0:.1f}s]", flush=True)

    # ------------------------------------------------------- allocation (greedy)
    lam_all, mse_all = [], []
    for h in range(NKV):
        Y = pr.K[h] @ Ps[h].T
        mse = {0: Y.var(0).astype(np.float64)}
        for b in range(1, 6):
            L = fit_lev(Y, 1 << b, iters=6)
            mse[b] = ((Y - u_of(code_of(Y, L), L)) ** 2).mean(0).astype(np.float64)
            del L
        lam_all.append(np.diag(Ps[h].astype(np.float64) @ Ms[h] @ Ps[h].astype(np.float64).T))
        mse_all.append(mse)
        del Y
    lam = np.concatenate(lam_all)
    mseA = np.stack([np.concatenate([mse_all[h][b] for h in range(NKV)]) for b in range(6)])
    idx = np.arange(NKV * NQ)
    bd = np.zeros(NKV * NQ, int)
    cur = mseA[0].copy()
    while bd.sum() < BITS * NKV:
        nxt = np.minimum(bd + 1, 5)
        gain = (cur - mseA[nxt, idx]) * lam
        d = int(np.argmax(gain))
        if gain[d] <= 1e-15:
            break
        cur[d] = mseA[bd[d] + 1, d]
        bd[d] += 1
    bits = bd.reshape(NKV, NQ)
    print("per-head bits:", bits.sum(1).tolist(), " total", int(bits.sum()), flush=True)

    # --------------------------------------------- container-native base encode
    Kb, codes_h, levels_h = [], [], []
    for h in range(NKV):
        Y = pr.K[h] @ Ps[h].T
        b = bits[h]
        Ld = np.zeros((NQ, 32), np.float32)
        ch = np.zeros((nmax, NQ), np.uint8)
        for bb in np.unique(b):
            cols = b == bb
            if bb == 0:
                Ld[cols, 0] = Y[:, cols].mean(0)
                continue
            Lc = f16(fit_lev(Y[:, cols], 1 << bb, iters=6))
            Ld[cols, :(1 << bb)] = Lc
            ch[:, cols] = code_of(Y[:, cols], Lc)
        Kb.append((u_of(ch, Ld) @ np.linalg.inv(Ps[h]).T).astype(np.float32))
        codes_h.append(ch)
        levels_h.append(Ld)
        del Y
    print(f"base encoded  [{time.time()-t0:.1f}s]", flush=True)

    # ------------------------------------------------------- sketch (container)
    SG = {h: f16(np.linalg.qr(np.random.default_rng(7000 + h)
                              .standard_normal((32, 32)))[0]) for h in range(NKV)}
    signs, norms, nscale, sq_h, Kq = {}, {}, {}, {}, []
    for h in range(NKV):
        r = pr.K[h].astype(np.float64) - Kb[h].astype(np.float64)
        z = r @ U32[h]
        n = np.linalg.norm(z, axis=1)
        ns = float(max(n.max(), 1e-30))
        nq = np.clip(np.round(n / ns * 255.0), 0, 255).astype(np.uint8)
        nd = nq.astype(np.float64) / 255.0 * ns
        y = (z / np.maximum(nd, 1e-30)[:, None]) @ SG[h].T
        L = f16(fit_lev(y, 4, iters=10))                   # (32,4) f16
        yq = u_of(code_of(y, L), L)
        delta = (nd[:, None] * yq) @ SG[h] @ U32[h].T
        Kq.append((Kb[h].astype(np.float64) + delta).astype(np.float32))
        signs[h] = code_of(y, L).astype(np.uint8)          # (n,32) 0..3
        norms[h] = nq
        nscale[h] = ns
        sq_h[h] = L
        del r, z, n, y, L, yq, delta
    print(f"sketch encoded  [{time.time()-t0:.1f}s]", flush=True)

    # ------------------------------------------------ bit geometry (per key)
    head_bits = bits.sum(1).astype(np.int64)               # 8
    head_off = np.concatenate([[0], np.cumsum(head_bits)])  # 9
    row_bits = int(head_bits.sum())
    assert row_bits == BITS * NKV
    chan_off = np.zeros((NKV, NQ), np.int64)
    chan_b = np.zeros((NKV, NQ), np.int64)
    for h in range(NKV):
        chan_off[h] = head_off[h] + np.concatenate([[0], np.cumsum(bits[h])[:-1]])
        chan_b[h] = bits[h]

    # --------------------------------------------------------------- PACK: bits
    bitmat = np.zeros((nmax, row_bits), np.uint8)
    for h in range(NKV):
        for d in range(NQ):
            b = int(bits[h, d])
            if b == 0:
                continue
            v = codes_h[h][:, d]
            for k in range(b):
                bitmat[:, chan_off[h, d] + k] = (v >> k) & 1
    packed = np.packbits(bitmat, axis=1, bitorder="little")   # (nmax, 384)
    assert packed.shape[1] == row_bits // 8 == 384

    # -------------------------------------------------------------- PACK: levels
    lv, lv_bytes = [], 0
    for h in range(NKV):
        flat = np.concatenate([levels_h[h][d, :(1 << int(bits[h, d]))] for d in range(NQ)])
        flat = flat.astype(np.float16)
        lv.append(flat)
        lv_bytes += flat.nbytes

    # ------------------------------------------------------- PACK: signs/norms
    sig, nrm = {}, {}
    for h in range(NKV):
        sb = np.zeros((nmax, 8), np.uint8)
        for d in range(32):
            sb[:, d // 4] |= (signs[h][:, d] & 3) << (2 * (d % 4))
        sig[h] = sb
        nrm[h] = norms[h]
    print(f"packed (bitmat {bitmat.nbytes/1e6:.1f} MB, levels {lv_bytes/1024:.1f} KiB)  "
          f"[{time.time()-t0:.1f}s]", flush=True)

    # ----------------------------------------------------------------- UNPACK
    # 1) base: unpack bits, gather variable-width fields per channel
    ubits = np.unpackbits(packed, axis=1, bitorder="little")   # (nmax, 3072)
    Kb2 = []
    for h in range(NKV):
        Kh = np.zeros((nmax, NQ), np.float32)
        for b in np.unique(bits[h]):
            if b == 0:
                cols = np.where(bits[h] == 0)[0]
                Kh[:, cols] = levels_h[h][cols, 0]
                continue
            cols = np.where(bits[h] == b)[0]
            off = chan_off[h, cols]
            vals = np.zeros((nmax, len(cols)), np.int32)
            for k in range(int(b)):
                vals += ubits[:, off + k].astype(np.int32) << k
            Kh[:, cols] = levels_h[h][cols[None, :], vals]
        Kb2.append((Kh @ np.linalg.inv(Ps[h]).T).astype(np.float32))
    # 2) signs/norm -> delta
    Kq2 = []
    for h in range(NKV):
        yq = np.empty((nmax, 32), np.float32)
        for d in range(32):
            yq[:, d] = (sig[h][:, d // 4] >> (2 * (d % 4))) & 3
        yq = sq_h[h][np.arange(32)[None, :], yq.astype(np.int64)]
        nd = nrm[h].astype(np.float64) / 255.0 * nscale[h]
        delta = (nd[:, None] * yq.astype(np.float64)) @ SG[h] @ U32[h].T
        Kq2.append((Kb2[h].astype(np.float64) + delta).astype(np.float32))
    print(f"unpacked  [{time.time()-t0:.1f}s]", flush=True)

    # -------------------------------------------------------------- round-trip
    d_kb = max(float(np.abs(Kb2[h] - Kb[h]).max()) for h in range(NKV))
    d_kq = max(float(np.abs(Kq2[h] - Kq[h]).max()) for h in range(NKV))
    print(f"round-trip max|Kb_packed - Kb_arm| {d_kb:.3e}   "
          f"max|Keff_packed - Keff_arm| {d_kq:.3e}", flush=True)

    # ---------------------------------------------------------------- evaluate
    V = np.load(args.varm)["V"].astype(np.float32)
    V = [V[h] for h in range(NKV)]

    def rec(tag, Kl, Vl, kb, vb, note=""):
        e, c = pr.err(Kl, Vl)
        out = {"all": pct(e.ravel()), "even": pct(e[even].ravel()),
               "odd": pct(e[odd].ravel())}
        s = out["odd"]
        print(f"  {tag:<34} odd {s['mean']:7.3f}%  cos {np.mean(c[odd]):.6f}  "
              f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
              f"| all {out['all']['mean']:6.3f}  {kb+vb:7.3f} B", flush=True)
        return dict(tag=tag, kb=kb, vb=vb,
                    odd_mean=s["mean"], odd_cos=float(np.mean(c[odd])),
                    odd_p90=s["p90"], odd_p99=s["p99"], odd_worst=s["worst"],
                    even_mean=out["even"]["mean"], all_mean=out["all"]["mean"],
                    note=note)

    print("\n== K9 pack/unpack, even-fit / odd-test ==")
    rows_out = []
    # bytes are the same for the packed and in-memory rows (same container size)
    codes_b = row_bits / 8.0 / NKV
    levels_b = lv_bytes / nmax / NKV
    signs_b = 8.0
    norm_b = 1.0
    k_b = codes_b + levels_b + signs_b + norm_b
    side_b = (NKV * (U32[0].size * 2 + 32 * 32 * 2 + 32 * 4 * 2)) / nmax / NKV
    total = k_b + VB
    rows_out.append(rec("K only, V exact (unpacked)", Kq2, None, k_b, 0.0))
    rows_out.append(rec("K9 + V 33233222 (unpacked)", Kq2, V, k_b, VB))
    rows_out.append(rec("K only (in-memory arm, ref)", Kq, None, k_b, 0.0))
    rows_out.append(rec("K9 + V (in-memory arm, ref)", Kq, V, k_b, VB))

    print(f"\nbytes/key/head: codes {codes_b:.3f} + levels {levels_b:.3f} + "
          f"signs {signs_b:.3f} + norm {norm_b:.3f} = K {k_b:.3f}; V {VB:.3f}; "
          f"total {total:.3f}", flush=True)
    print(f"sketch sidecar (U32+S+SQ, per-layer): {side_b:.3f} B/key/head "
          f"(16.2K amortised), {side_b*16160/500000:.3f} at 500K; "
          f"all-in {total+side_b:.3f} / {total+side_b*16160/500000:.3f}", flush=True)
    gate = dict(mean=5.6, p99=20.4, worst=27.4)
    s = rows_out[1]
    print(f"gate mean<=5.6: {s['odd_mean']:.3f} {'PASS' if s['odd_mean']<=5.6 else 'FAIL'}; "
          f"p99<=20.4: {s['odd_p99']:.2f} {'PASS' if s['odd_p99']<=20.4 else 'FAIL'}; "
          f"worst<=27.4: {s['odd_worst']:.2f} {'PASS' if s['odd_worst']<=27.4 else 'FAIL'}; "
          f"bytes==97.26: {total:.3f} {'PASS' if abs(total-97.26)<0.005 else 'FAIL'}", flush=True)

    with open(os.path.join(args.out, "pack_report.csv"), "w") as fh:
        fh.write("arm,k_bytes,v_bytes,total,odd_mean,odd_cos,odd_p90,odd_p99,odd_worst,"
                 "even_mean,all_mean,note\n")
        for r in rows_out:
            fh.write("{},{:.3f},{:.3f},{:.3f},{:.5f},{:.7f},{:.5f},{:.5f},{:.5f},"
                     "{:.5f},{:.5f},{}\n".format(
                         r["tag"], r["kb"], r["vb"], r["kb"] + r["vb"],
                         r["odd_mean"], r["odd_cos"], r["odd_p90"], r["odd_p99"],
                         r["odd_worst"], r["even_mean"], r["all_mean"], r["note"]))
    with open(os.path.join(args.out, "k9_bytes.json"), "w") as fh:
        json.dump(dict(per_head_bits=bits.sum(1).tolist(),
                       bits_matrix=bits.tolist(),
                       codes_b=codes_b, levels_b=levels_b, signs_b=signs_b,
                       norm_b=norm_b, k_b=k_b, v_b=VB, total=total,
                       sidecar_16k=side_b, sidecar_500k=side_b * 16160 / 500000,
                       roundtrip_kb=d_kb, roundtrip_keff=d_kq), fh, indent=1)
    np.savez(os.path.join(args.out, "k9_eff.npz"),
             K=np.stack(Kq2).astype(np.float16))
    print(f"\nwrote {args.out}/pack_report.csv, k9_bytes.json, k9_eff.npz  "
          f"[{time.time()-t0:.0f}s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
