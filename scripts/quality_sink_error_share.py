#!/usr/bin/env python3
"""Absolute q4 output error removed by the f16 sink, 16K layer-5 f16 truth.

For P in {16,128}: reference = f16 K/V; full = q4 K/V; sink = q4 except the
first P keys use f16 K/V.  Reports mean relative output error per head and the
fraction of the q4 error removed.  This is the like-for-like SealKV number
(their 1.5% of cache -> 38% of error).
"""
import json
import sys

import numpy as np

DUMP = "results/raw/kv16-16k/dump"
OUT = "results/raw/quality-sink"
HD = 128
NKV = 8
PS = [16, 128, 1024]
NQ = 48


def q4_0(x):
    sh = x.shape
    xb = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 4, 32)
    mx = np.take_along_axis(xb, np.abs(xb).argmax(-1, keepdims=True), -1)
    d = (mx / -8.0).astype(np.float16).astype(np.float32)
    id_ = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.trunc(xb * id_ + 8.5), 0, 15)
    return ((q - 8.0) * d).reshape(sh)


def main():
    k = np.fromfile(f"{DUMP}/l5_k.bin", dtype=np.float16).reshape(-1, NKV, HD).astype(np.float32)
    v = np.fromfile(f"{DUMP}/l5_v.bin", dtype=np.float16).reshape(-1, NKV, HD).astype(np.float32)
    q = np.fromfile(f"{DUMP}/l5_q.bin", dtype=np.float32).reshape(96, 24, HD)
    bias = np.fromfile(f"{DUMP}/l5_bias.bin", dtype=np.float32).reshape(96, 24, 1025)
    mask = np.fromfile(f"{DUMP}/l5_mask.bin", dtype=np.float16).reshape(96, -1)
    qpos = np.array([int(np.nonzero(mask[t].astype(np.float32) == 0.0)[0].max())
                     for t in range(96)])
    n = int(qpos.max()) + 1
    qi = np.linspace(0, 95, NQ).astype(np.int64)
    kq, vq = q4_0(k), q4_0(v)

    def attn(kk, vv, t, kk_lo=None, vv_lo=None, P=0):
        p = qpos[t]
        dd = p - np.arange(p + 1)
        brow = np.minimum(dd, 1024)
        s = np.empty((24, p + 1), np.float32)
        for kv in range(NKV):
            s[kv * 3:kv * 3 + 3] = (q[t, kv * 3:kv * 3 + 3] @ kk[:p + 1, kv].T) * np.float32(1 / np.sqrt(HD))
            s[kv * 3:kv * 3 + 3] += bias[t, kv * 3:kv * 3 + 3][:, brow]
            if P:
                s[kv * 3:kv * 3 + 3, :P] = (q[t, kv * 3:kv * 3 + 3] @ kk_lo[:P, kv].T) * np.float32(1 / np.sqrt(HD))
                s[kv * 3:kv * 3 + 3, :P] += bias[t, kv * 3:kv * 3 + 3][:, brow[:P]]
        mx = s.max(1, keepdims=True)
        w = np.exp(s - mx)
        p_ = w / w.sum(1, keepdims=True)
        o = np.zeros((24, HD), np.float32)
        for kv in range(NKV):
            if P:
                o[kv * 3:kv * 3 + 3] = (p_[kv * 3:kv * 3 + 3, :P] @ vv_lo[:P, kv] +
                                         p_[kv * 3:kv * 3 + 3, P:p + 1] @ vv[P:p + 1, kv])
            else:
                o[kv * 3:kv * 3 + 3] = p_[kv * 3:kv * 3 + 3] @ vv[:p + 1, kv]
        return o

    ref = np.array([attn(k, v, t) for t in qi])
    full = np.array([attn(kq, vq, t) for t in qi])
    nr = np.linalg.norm(ref, axis=-1)
    e_full = np.linalg.norm(full - ref, axis=-1) / np.maximum(nr, 1e-12)
    rep = {"n": n, "queries": NQ, "uniform": {}}
    for P in PS:
        sink = np.array([attn(kq, vq, t, k, v, P) for t in qi])
        e = np.linalg.norm(sink - ref, axis=-1) / np.maximum(nr, 1e-12)
        rep[f"first{P}"] = {
            "full_rel_pct": float(100 * e_full.mean()),
            "sink_rel_pct": float(100 * e.mean()),
            "removed_frac_of_error": float(1 - e.mean() / e_full.mean()),
            "removed_frac_by_head": [float(1 - e[:, h].mean() / e_full[:, h].mean())
                                     for h in range(24)],
            "uniform_share": P / n,
        }
    json.dump(rep, open(f"{OUT}/sink_error_share.json", "w"), indent=2)
    lines = [f"16K layer-5 f16 truth, n={n}, {NQ} queries",
             "P      full%   sink%   error-removed  uniform-share"]
    for P in PS:
        r = rep[f"first{P}"]
        lines.append(f"{P:<6} {r['full_rel_pct']:>7.3f} {r['sink_rel_pct']:>7.3f} "
                     f"{100*r['removed_frac_of_error']:>12.2f}% {100*r['uniform_share']:>12.3f}%")
    lines.append("")
    lines.append("per-head error removed (P=16 / P=128):")
    for h in range(24):
        lines.append(f"  h{h:02d} {100*rep['first16']['removed_frac_by_head'][h]:>7.2f}% "
                     f"{100*rep['first128']['removed_frac_by_head'][h]:>7.2f}%")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/sink_error_share.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
