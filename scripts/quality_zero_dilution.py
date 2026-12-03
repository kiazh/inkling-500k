#!/usr/bin/env python3
"""Quantify the attention corruption of the srv31 checkpoint (CPU only).

srv31 (kv48-srv31-*) is a chunk-0 checkpoint: keys 0..16,383 are real, keys
16,384..499,994 are all-zero K and V. The QA harness loads it at ctx=499,995
and attends over all of them, so every query sees

  * 16,384 real keys, all farther than 1024 (the document head);
  * 482,587 far zero keys: score = (0 + 0) * tau = 0, V = 0;
  * 1,024 near zero keys (positions 498,971..499,994): score = bias(d) * tau,
    V = 0 - i.e. the entire recent window is score-only, no content.

The engine's sink convention is recovered from the dump's bias row 1024,
which is -sink: p = exp(s)/(exp(sink) + sum exp(s)) with s = dot*scale + b.

Arms, on the real layer-5 dump (96 queries, 16,384 keys, f16 K/V, real bias):
  A  16K real, tau16                       (the 16K regime, 10/10 QA)
  B  16K real, tau500                      (the 500K temperature)
  C  A + 483,611 far zeros                 (far-tail dilution only)
  D  C at tau500
  E  500K real keys via 30.5 stationary copies of the 16K scores  [P]
  F  E at tau500
  G  A + 483,611 far zeros + 1,024 near zeros replaced by bias-only scores
  H  G at tau500
"""
import json
import os

import numpy as np

DUMP = "results/raw/kv16-16k/dump"
OUT = "results/raw/quality-500k"
HD = 128
NKV = 8
NQH = 24
N_FAR_ZERO = 499_995 - 16_384 - 1_024   # far zero keys in srv31
N_NEAR_ZERO = 1_024
N_REAL_500K = 499_995
TAU16 = 1.0 + 0.1 * np.log(16064 / 8192.0)
TAU500 = 1.0 + 0.1 * np.log(500_352 / 8192.0)
REPS = N_REAL_500K / 16_384.0

ARMS = ("A_16k_tau16", "B_16k_tau500", "C_far_zero_tau16", "D_far_zero_tau500",
        "E_500k_real_tau16", "F_500k_real_tau500", "G_srv31_tau16", "H_srv31_tau500")


def main():
    os.makedirs(OUT, exist_ok=True)
    q = np.fromfile(f"{DUMP}/l5_q.bin", dtype=np.float32).reshape(96, NQH, HD)
    k = np.fromfile(f"{DUMP}/l5_k.bin", dtype=np.float16).reshape(-1, NKV, HD).astype(np.float32)
    v = np.fromfile(f"{DUMP}/l5_v.bin", dtype=np.float16).reshape(-1, NKV, HD).astype(np.float32)
    bias = np.fromfile(f"{DUMP}/l5_bias.bin", dtype=np.float32).reshape(96, NQH, 1025)
    mask = np.fromfile(f"{DUMP}/l5_mask.bin", dtype=np.float16).reshape(96, -1)
    qpos = np.array([int(np.nonzero(mask[t].astype(np.float32) == 0.0)[0].max()) for t in range(96)])
    scale = np.float32(1.0 / np.sqrt(HD))
    ratio = np.float32(TAU500 / TAU16)

    acc = {a: {"top1": [], "top10": [], "ent": [], "out": [], "rel": [], "cos": []}
           for a in ARMS}
    for t in range(96):
        p = int(qpos[t])
        n = p + 1
        rows = np.minimum(p - np.arange(n), 1024)
        sink = -bias[t, :, 1024]
        for kv in range(NKV):
            lo = kv * 3
            qq = q[t, lo:lo + 3]
            base = (qq @ k[:n, kv].T) * scale + bias[t, lo:lo + 3][:, rows]
            sk = sink[lo:lo + 3, None].astype(np.float64)
            vv = v[:n, kv].astype(np.float64)
            e0 = np.exp(base.astype(np.float64))
            zs = np.exp(sk)
            keep = n - N_NEAR_ZERO
            near_e = np.exp(base[:, keep:].astype(np.float64))   # bias-only score, same b
            near_v = vv[keep:]
            for arm in ARMS:
                s = base.astype(np.float64)
                if arm.endswith("tau500"):
                    s *= ratio
                    e = np.exp(s)
                    ne = np.exp(s[:, keep:])
                else:
                    e = e0
                    ne = near_e
                if arm in ("A_16k_tau16", "B_16k_tau500"):
                    z = e.sum(1, keepdims=True) + zs
                    num = e @ vv
                    out = 1.0
                elif arm in ("C_far_zero_tau16", "D_far_zero_tau500"):
                    zr = e.sum(1, keepdims=True) + zs
                    z = zr + N_FAR_ZERO
                    num = e @ vv
                    out = float((zr / z).mean())
                elif arm in ("E_500k_real_tau16", "F_500k_real_tau500"):
                    z = e.sum(1, keepdims=True) * REPS + zs
                    num = (e @ vv) * REPS
                    out = 1.0
                else:  # G/H: the srv31 composition
                    zr = e[:, :keep].sum(1, keepdims=True) + zs
                    z = zr + ne.sum(1, keepdims=True) + N_FAR_ZERO
                    num = e[:, :keep] @ vv[:keep]
                    out = float((zr / z).mean())
                w = e / z if arm not in ("G_srv31_tau16", "H_srv31_tau500") else None
                if w is not None:
                    top1 = w.max(1)
                    kk = min(10, w.shape[1])
                    top10 = np.partition(w, w.shape[1] - kk, axis=1)[:, -kk:].sum(1)
                    ent = -(w * np.log(w + 1e-30)).sum(1)
                else:
                    ww = np.concatenate([e[:, :keep] / z, ne / z], axis=1)
                    top1 = ww.max(1)
                    kk = min(10, ww.shape[1])
                    top10 = np.partition(ww, ww.shape[1] - kk, axis=1)[:, -kk:].sum(1)
                    ent = -(ww * np.log(ww + 1e-300)).sum(1)
                o = num / z
                for j in range(3):
                    acc[arm]["top1"].append(float(top1[j]))
                    acc[arm]["top10"].append(float(top10[j]))
                    acc[arm]["ent"].append(float(ent[j]))
                    acc[arm]["out"].append(out)
                acc[arm].setdefault("o", []).append(o)

    ref = np.array(acc["A_16k_tau16"]["o"])  # [rows,128]
    for arm in ARMS:
        o = np.array(acc[arm]["o"])
        rel = np.linalg.norm(o - ref, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), 1e-12)
        cos = (o * ref).sum(-1) / np.maximum(
            np.linalg.norm(o, axis=-1) * np.linalg.norm(ref, axis=-1), 1e-12)
        acc[arm]["rel"] = rel
        acc[arm]["cos"] = cos

    rep = {"dump": DUMP, "n_far_zero": N_FAR_ZERO, "n_near_zero": N_NEAR_ZERO,
           "tau16": TAU16, "tau500": TAU500, "tau_ratio": float(ratio),
           "n_queries": 96, "rows": 96 * 24}
    for arm in ARMS:
        a = {kk: np.array(vv) for kk, vv in acc[arm].items() if kk != "o"}
        rep[arm] = {"top1_mean": float(a["top1"].mean()),
                    "top10_mean": float(a["top10"].mean()),
                    "entropy_mean": float(a["ent"].mean()),
                    "output_scale_mean": float(a["out"].mean()),
                    "rel_err_mean_pct": float(100 * a["rel"].mean()),
                    "rel_err_p95_pct": float(100 * np.percentile(a["rel"], 95)),
                    "cos_min": float(a["cos"].min()),
                    "cos_mean": float(a["cos"].mean())}
    b1 = rep["A_16k_tau16"]["top1_mean"]
    b10 = rep["A_16k_tau16"]["top10_mean"]
    for arm in ARMS:
        rep[arm]["top1_vs_16k"] = rep[arm]["top1_mean"] / b1
        rep[arm]["top10_vs_16k"] = rep[arm]["top10_mean"] / b10

    json.dump(rep, open(f"{OUT}/zero_dilution.json", "w"), indent=2)
    lines = ["attention corruption of the srv31 checkpoint, real layer-5 dump",
             f"96 queries, 16384 real keys; far zeros {N_FAR_ZERO}, near zeros {N_NEAR_ZERO}",
             f"tau16 {TAU16:.4f}  tau500 {TAU500:.4f}  ratio {TAU500 / TAU16:.4f}", ""]
    lines.append(f"{'arm':<22} {'top1':>8} {'x16k':>6} {'top10':>7} {'x16k':>6} "
                 f"{'H':>6} {'outsc':>6} {'rel%':>7} {'p95%':>7} {'cosmin':>8}")
    for arm in ARMS:
        r = rep[arm]
        lines.append(f"{arm:<22} {r['top1_mean']:>8.4f} {r['top1_vs_16k']:>6.3f} "
                     f"{r['top10_mean']:>7.4f} {r['top10_vs_16k']:>6.3f} "
                     f"{r['entropy_mean']:>6.2f} {r['output_scale_mean']:>6.3f} "
                     f"{r['rel_err_mean_pct']:>7.2f} {r['rel_err_p95_pct']:>7.2f} "
                     f"{r['cos_min']:>8.4f}")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/zero_dilution.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
