#!/usr/bin/env python3
"""Rank the remaining 500K causes on the real 16K layer-5 dump (CPU only).

Lean version: one pass per KV head, all 96 dumped queries, float32.

  A. q4_0 K only          (the engine's cache format: 4 blocks x 32, d = mx/-8)
  B. q4_0 V only
  C. q4_0 K+V
  D. tau: scores x (tau_500k / tau_16k) = the exact temperature change at 500K
  E. top-1 flip extrapolation from the measured per-key q4 score error

Reference is the dump itself (f16 K/V, post-clip Q/R, real bias table).
Outputs results/raw/qk-cap/kv_error.json and .txt
"""
import json
import os
import sys

import numpy as np

DUMP = "results/raw/kv16-16k/dump"
OUT = "results/raw/qk-cap"
HD = 128
NKV = 8
NQH = 24


def q4_0(x):
    amax = np.abs(x).max(axis=-1, keepdims=True)
    mx = np.take_along_axis(x, np.abs(x).argmax(axis=-1, keepdims=True), axis=-1)
    d = mx / -8.0
    with np.errstate(divide="ignore"):
        id_ = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.trunc(x * id_ + 8.5), 0.0, 15.0)
    return (q - 8.0) * d


def main():
    os.makedirs(OUT, exist_ok=True)
    q = np.fromfile(f"{DUMP}/l5_q.bin", dtype=np.float32).reshape(96, NQH, HD)
    k16 = np.fromfile(f"{DUMP}/l5_k.bin", dtype=np.float16).reshape(-1, NKV, HD)
    v16 = np.fromfile(f"{DUMP}/l5_v.bin", dtype=np.float16).reshape(-1, NKV, HD)
    bias = np.fromfile(f"{DUMP}/l5_bias.bin", dtype=np.float32).reshape(96, NQH, 1025)
    mask = np.fromfile(f"{DUMP}/l5_mask.bin", dtype=np.float16).reshape(96, -1)

    N = k16.shape[0]
    qpos = np.array([int(np.nonzero(mask[t].astype(np.float32) == 0.0)[0].max()) for t in range(96)])
    scale = np.float32(1.0 / np.sqrt(HD))
    kq = q4_0(k16.reshape(N, NKV, 4, 32).astype(np.float32)).reshape(N, NKV, HD)
    vq = q4_0(v16.reshape(N, NKV, 4, 32).astype(np.float32)).reshape(N, NKV, HD)
    k16f = k16.astype(np.float32)
    v16f = v16.astype(np.float32)

    tau16 = 1.0 + 0.1 * np.log((qpos[-1] + 1) / 8192.0)
    tau5 = 1.0 + 0.1 * np.log(500352 / 8192.0)
    ratio = np.float32(tau5 / tau16)

    variants = {
        "ref": (k16f, v16f, 1.0),
        "q4K": (kq, v16f, 1.0),
        "q4V": (k16f, vq, 1.0),
        "q4KV": (kq, vq, 1.0),
        "tau500k": (k16f, v16f, ratio),
        "tau_dropped16k": (k16f, v16f, np.float32(1.0 / tau16)),
    }
    outs = {name: np.zeros((96, NQH, HD), dtype=np.float32) for name in variants}
    tops = {name: np.zeros((96, NQH), dtype=np.int64) for name in variants}
    marg = {name: np.zeros((96, NQH), dtype=np.float32) for name in variants}

    for t in range(96):
        p = qpos[t]
        n = p + 1
        dd = p - np.arange(n)
        brow = np.minimum(dd, 1024)
        for kv in range(NKV):
            qq = q[t, kv * 3:kv * 3 + 3, :]                     # (3,128)
            b = bias[t, kv * 3:kv * 3 + 3, :][:, brow]          # (3,n)
            for name, (kk, vv, tm) in variants.items():
                s = (qq @ kk[:n, kv, :].T) * scale + b
                if tm != 1.0:
                    s *= tm
                mx = s.max(1, keepdims=True)
                w = np.exp(s - mx)
                w /= w.sum(1, keepdims=True)
                outs[name][t, kv * 3:kv * 3 + 3] = w @ vv[:n, kv, :]
                tp = w.argmax(1)
                tops[name][t, kv * 3:kv * 3 + 3] = tp
                ss = np.sort(w, 1)
                marg[name][t, kv * 3:kv * 3 + 3] = ss[:, -1] - ss[:, -2]

    ref = outs["ref"]
    rep = {"dump": DUMP, "n_keys": N, "qpos": [int(qpos[0]), int(qpos[-1])],
           "tau16": float(tau16), "tau500k": float(tau5), "tau_ratio": float(ratio)}
    for name in variants:
        if name == "ref":
            continue
        d = outs[name] - ref
        rel = np.linalg.norm(d, axis=-1) / (np.linalg.norm(ref, axis=-1) + 1e-12)
        cos = (outs[name] * ref).sum(-1) / (
            np.linalg.norm(outs[name], axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-12)
        rep[name] = {
            "rel_err_mean_pct": float(100 * rel.mean()),
            "rel_err_p95_pct": float(100 * np.percentile(rel, 95)),
            "rel_err_max_pct": float(100 * rel.max()),
            "cos_min": float(cos.min()),
            "top1_flips": int((tops[name] != tops["ref"]).sum()),
            "top1_rows": int(tops[name].size),
            "margin_ratio_mean": float((marg[name] / (marg["ref"] + 1e-30)).mean()),
        }

    # E. flip extrapolation on one query head per KV head (24 heads, all keys)
    per_key = []
    for t in range(96):
        p = qpos[t]
        keys = np.arange(0, p + 1)
        dd = p - keys
        b = bias[t, :, :][:, np.minimum(dd, 1024)]
        for kv in range(NKV):
            qq = q[t, kv * 3:kv * 3 + 3]
            s16 = (qq @ k16f[:p + 1, kv, :].T) * scale + b[kv * 3:kv * 3 + 3]
            sq = (qq @ kq[:p + 1, kv, :].T) * scale + b[kv * 3:kv * 3 + 3]
            e = sq - s16
            for j in range(3):
                top = int(s16[j].argmax())
                gap = s16[j, top] - s16[j]
                gap[top] = np.inf
                per_key.append(float(((e[j] - e[j, top]) > gap).sum()) / keys.size)
    per_key = np.array(per_key)
    rep["flip"] = {
        "rows": int(per_key.size),
        "mean_per_key_flip_prob": float(per_key.mean()),
        "p95_per_key_flip_prob": float(np.percentile(per_key, 95)),
        "projected_flips_per_head_at_500k": float(per_key.mean() * 500352),
    }

    # F. score-error distribution and top-1 gap on the same rows (one q head per
    # KV head): the two numbers behind the "q4 flips are not amplified" argument.
    errs = []
    gaps = []
    sstds = []
    top1p = []
    ents = []
    for t in range(96):
        p = qpos[t]
        dd = p - np.arange(p + 1)
        brow = np.minimum(dd, 1024)
        for kv in range(NKV):
            qq = q[t, kv * 3, :]
            s16 = (qq @ k16f[:p + 1, kv, :].T) * scale + bias[t, kv * 3, brow]
            sq = (qq @ kq[:p + 1, kv, :].T) * scale + bias[t, kv * 3, brow]
            errs.append(sq - s16)
            gaps.append(float(np.sort(s16)[-1] - np.sort(s16)[-2]))
            sstds.append(float(s16.std()))
            w = np.exp(s16 - s16.max())
            w /= w.sum()
            top1p.append(float(w.max()))
            ents.append(float(-(w * np.log(w + 1e-30)).sum()))
    e = np.concatenate(errs)
    rep["score_err"] = {
        "rows": int(e.size),
        "mean": float(e.mean()),
        "std": float(e.std()),
        "p99_abs": float(np.percentile(np.abs(e), 99)),
        "max_abs": float(np.abs(e).max()),
        "score_std_mean": float(np.mean(sstds)),
        "top1_gap_median": float(np.median(gaps)),
        "top1_gap_p10": float(np.percentile(gaps, 10)),
        "softmax_top1_mean": float(np.mean(top1p)),
        "softmax_entropy_mean": float(np.mean(ents)),
    }

    with open(f"{OUT}/kv_error.json", "w") as f:
        json.dump(rep, f, indent=2)
    lines = [f"dump {DUMP} N={N} qpos {qpos[0]}..{qpos[-1]} tau16 {tau16:.4f} tau500k {tau5:.4f} ratio {ratio:.4f}"]
    for name in ("q4K", "q4V", "q4KV", "tau500k", "tau_dropped16k"):
        r = rep[name]
        lines.append(f"{name:<16} rel {r['rel_err_mean_pct']:.3f}% p95 {r['rel_err_p95_pct']:.3f}% "
                     f"max {r['rel_err_max_pct']:.3f}% cos {r['cos_min']:.6f} "
                     f"top1 flips {r['top1_flips']}/{r['top1_rows']} margin x{r['margin_ratio_mean']:.3f}")
    f_ = rep["flip"]
    lines.append("flip: rows {rows} mean/key {mean_per_key_flip_prob:.3e} p95 {p95_per_key_flip_prob:.3e} "
                 "-> {projected_flips_per_head_at_500k:.2f} flips/head at 500K".format(**f_))
    s_ = rep["score_err"]
    lines.append("score err: std {std:.4f} p99|e| {p99_abs:.4f} max|e| {max_abs:.4f}; "
                 "score std {score_std_mean:.3f}; top1 gap median {top1_gap_median:.3f} p10 {top1_gap_p10:.3f}; "
                 "softmax top1 {softmax_top1_mean:.3f} entropy {softmax_entropy_mean:.2f}"
                 .format(**s_))
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/kv_error.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
