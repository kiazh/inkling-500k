#!/usr/bin/env python3
"""Does q4 K error grow into a retrieval-scale error at 500K? (CPU only)

The 16K measurement (qk-cap/kv_error.txt) says q4 K+V costs 5.26% of the
attention output per visit, with a q4 *score* error of std 0.2723 on real
layer-5 scores. This script applies that measured score-noise magnitude to the
engine's real 500K geometry (Q from qdump-500k-c30, K and V from kv48-c30-s23)
and computes the first-order attention-output error at N = 498,971 keys:

    out = sum_i p_i V_i,  dp_i = p_i (d_i - sum_j p_j d_j)
    Var(out) = sigma^2 sum_i p_i^2 |V_i - out|^2

so rel_err ~= sigma * sqrt(sum p_i^2 |V_i - out|^2) / |out|, evaluated exactly
over the real 500K p_i and V_i. No sampling of the 500K keys; only the noise
magnitude sigma is imported from the 16K measurement. One Monte-Carlo draw is
also computed as a check on the first-order form.

The noise model is independent per (query,head,key), which is *more* mixing than
the real per-key q4 error (correlated across the 3 q heads of a KV head).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality_500k_geometry import KDIR, NKV, OUT, QDUMP, TAU, KPlane, load_q  # noqa: E402

HD = 128
NQ = 32
SIG = 0.2723
CHUNK = 1 << 15


def main():
    qd, layers = load_q(QDUMP, 7)
    qidx = np.linspace(0, qd.shape[0] - 1, NQ).astype(np.int64)
    q = np.ascontiguousarray(qd[qidx].astype(np.float32))
    kp = KPlane(f"{KDIR}/kv48-c30-s23.bin")
    vp = KPlane(f"{KDIR}/kv48-c30-s23.bin", which="v")
    far = kp.n - 1024
    scale = np.float32(1.0 / np.sqrt(HD)) * np.float32(TAU)
    rng = np.random.default_rng(12345)

    # pass 1: m and Z
    m = np.full((NQ, 24), -np.inf)
    Z = np.zeros((NQ, 24))
    for lo in range(0, far, CHUNK):
        hi = min(lo + CHUNK, far)
        for kv in range(NKV):
            kb = kp.deq_range(kv, lo, hi)
            s = (q[:, kv * 3:kv * 3 + 3] @ kb.T) * scale
            for j in range(3):
                h = kv * 3 + j
                sj = s[:, j]
                cm = sj.max(1)
                nm = np.maximum(m[:, h], cm)
                Z[:, h] = Z[:, h] * np.exp(m[:, h] - nm) + np.exp(sj - nm[:, None]).sum(1)
                m[:, h] = nm

    # pass 2: out, sum p^2 |V-out|^2, one MC draw
    out = np.zeros((NQ, 24, HD))
    A = np.zeros((NQ, 24, HD))     # sum p^2 V
    S2 = np.zeros((NQ, 24))        # sum p^2
    B = np.zeros((NQ, 24))         # sum p^2 |V|^2
    out_mc = np.zeros((NQ, 24, HD))
    vnorm = 0.0
    vcount = 0
    for lo in range(0, far, CHUNK):
        hi = min(lo + CHUNK, far)
        for kv in range(NKV):
            kb = kp.deq_range(kv, lo, hi)
            vb = vp.deq_range(kv, lo, hi).astype(np.float64)
            s = (q[:, kv * 3:kv * 3 + 3] @ kb.T) * scale
            for j in range(3):
                h = kv * 3 + j
                e = np.exp(s[:, j] - m[:, h, None])
                w = e / Z[:, h, None]
                p = w.astype(np.float64)
                out[:, h] += p @ vb
                A[:, h] += (p * p) @ vb
                S2[:, h] += (p * p).sum(1)
                B[:, h] += (p * p) @ (vb * vb).sum(1)
                sn = s[:, j] + rng.normal(0.0, SIG, s[:, j].shape).astype(np.float32)
                out_mc[:, h] += (np.exp(sn - m[:, h, None]) / Z[:, h, None]) @ vb
            vnorm += float(np.linalg.norm(vb, axis=-1).sum())
            vcount += vb.shape[0] * NKV

    nc = np.linalg.norm(out, axis=-1)
    var = B - 2.0 * (A * out).sum(-1) + (nc ** 2) * S2
    var = np.maximum(var, 0.0)
    rel_first = SIG * np.sqrt(var) / np.maximum(nc, 1e-12)
    d = out_mc - out
    rel_mc = np.linalg.norm(d, axis=-1) / np.maximum(nc, 1e-12)
    csm = (out_mc * out).sum(-1) / np.maximum(np.linalg.norm(out_mc, axis=-1) * nc, 1e-12)
    rep = {"qdump": QDUMP, "k": f"{KDIR}/kv48-c30-s23.bin", "n_queries": NQ,
           "n_keys": int(far), "sigma": SIG,
           "out_norm_mean": float(nc.mean()),
           "v_norm_mean": vnorm / max(vcount, 1),
           "out_over_v": float(nc.mean() / (vnorm / max(vcount, 1))),
           "sum_p2_mean": float(S2.mean()),
           "rel_err_first_order_mean_pct": float(100 * rel_first.mean()),
           "rel_err_first_order_p95_pct": float(100 * np.percentile(rel_first, 95)),
           "rel_err_mc_mean_pct": float(100 * rel_mc.mean()),
           "rel_err_mc_p95_pct": float(100 * np.percentile(rel_mc, 95)),
           "cos_mc_mean": float(csm.mean()), "cos_mc_min": float(csm.min())}
    json.dump(rep, open(f"{OUT}/q4_noise_500k.json", "w"), indent=2)
    lines = ["q4 score noise on the real 500K layer-23 geometry (first-order + 1 MC draw)",
             f"{NQ} queries, {far} keys, sigma {SIG} (measured at 16K)",
             f"attention output norm {rep['out_norm_mean']:.4f}, mean V norm {rep['v_norm_mean']:.4f}, "
             f"ratio {rep['out_over_v']:.4f}; sum p^2 {rep['sum_p2_mean']:.2e}",
             f"rel err first-order mean {rep['rel_err_first_order_mean_pct']:.2f}% "
             f"p95 {rep['rel_err_first_order_p95_pct']:.2f}%",
             f"rel err MC mean {rep['rel_err_mc_mean_pct']:.2f}% p95 {rep['rel_err_mc_p95_pct']:.2f}% "
             f"cos mean {rep['cos_mc_mean']:.4f} min {rep['cos_mc_min']:.4f}"]
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/q4_noise_500k.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
