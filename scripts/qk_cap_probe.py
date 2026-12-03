#!/usr/bin/env python3
"""Q/K cap probe on the llama.cpp 16K layer-5 dump.

The dump (results/raw/kv16-16k/dump) is taken inside llama.cpp's own
build_attn_mha, i.e. AFTER inkling2.cpp applied
    Q = clip(q_clip * Qraw, 22.627417) * tau     (full-attn layer 5)
    K = clip(Kraw, 22.627417)
    V = rms_norm(Vraw)
    R = clip(rel_clip * Rraw, 8.0) * tau
and AFTER the 1025-row relative-bias table and its per-(key,query) index were built.

So the norms answer two questions:
  1. does the cap bind at 16K (fraction of rows sitting on the cap)?
  2. what does a correct post-cap row look like, for comparison with engine dumps?

Writes docs-ready numbers to results/raw/qk-cap/summary.txt and .json.
"""
import json
import os
import sys

import numpy as np

DUMP = "results/raw/kv16-16k/dump"
OUT = "results/raw/qk-cap"
CAP_Q = 22.627416610717773
CAP_R = 8.0
FLOOR = 8192
ALPHA = 0.1


def tau_of(pos):
    return 1.0 + ALPHA * np.log(max(1.0, (pos + 1) / FLOOR))


def head_norms(x, hd):
    # x: [tokens, heads, hd] or [keys, heads, hd]
    return np.linalg.norm(x.astype(np.float64), axis=-1)


def pctl(a, q):
    return float(np.percentile(a, q))


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {}

    q = np.fromfile(f"{DUMP}/l5_q.bin", dtype=np.float32).reshape(96, 24, 128)
    k = np.fromfile(f"{DUMP}/l5_k.bin", dtype=np.float16).reshape(16384, 8, 128)
    v = np.fromfile(f"{DUMP}/l5_v.bin", dtype=np.float16).reshape(16384, 8, 128)
    bias = np.fromfile(f"{DUMP}/l5_bias.bin", dtype=np.float32).reshape(96, 24, 1025)
    idx = np.fromfile(f"{DUMP}/l5_index.bin", dtype=np.int32).reshape(96, 16384)
    mask = np.fromfile(f"{DUMP}/l5_mask.bin", dtype=np.float16).reshape(96, 16384)

    # --- infer query positions from the mask: valid (0) keys are <= qpos
    qpos = []
    for t in range(96):
        valid = np.nonzero(mask[t].astype(np.float32) == 0.0)[0]
        qpos.append(int(valid.max()) if valid.size else -1)
    qpos = np.array(qpos, dtype=np.int64)
    tau = np.array([tau_of(p) for p in qpos])

    qn = head_norms(q, 128)                      # [96,24]
    kn = head_norms(k, 128)                      # [16384,8]
    vn = head_norms(v, 128)
    expected_qcap = CAP_Q * tau[:, None]

    rep["dump"] = {
        "q_shape": list(q.shape), "k_shape": list(k.shape), "v_shape": list(v.shape),
        "bias_shape": list(bias.shape), "index_shape": list(idx.shape),
        "mask_shape": list(mask.shape),
        "qpos_first": int(qpos[0]), "qpos_last": int(qpos[-1]),
        "tau_at_qpos_first": float(tau[0]), "tau_at_qpos_last": float(tau[-1]),
    }

    rep["q"] = {
        "max": float(qn.max()), "min": float(qn.min()),
        "median": float(np.median(qn)), "p01": pctl(qn, 1), "p99": pctl(qn, 99),
        "cap_x_tau_median": float(np.median(expected_qcap)),
        "frac_at_cap_tau_0.999": float((qn >= 0.999 * expected_qcap).mean()),
        "frac_at_cap_tau_0.9999": float((qn >= 0.9999 * expected_qcap).mean()),
        "frac_over_cap_tau_1.001": float((qn > 1.001 * expected_qcap).mean()),
        "max_over_cap_tau": float((qn / expected_qcap).max()),
        # how far from the *untaued* cap: if Q were dumped pre-tau
        "frac_at_cap_0.999_untaued": float((qn >= 0.999 * CAP_Q).mean()),
    }

    rep["k"] = {
        "max": float(kn.max()), "min": float(kn.min()),
        "median": float(np.median(kn)), "p99": pctl(kn, 99),
        "frac_at_cap_0.999": float((kn >= 0.999 * CAP_Q).mean()),
        "frac_at_cap_0.9999": float((kn >= 0.9999 * CAP_Q).mean()),
        "frac_over_cap_1.001": float((kn > 1.001 * CAP_Q).mean()),
        "max_over_cap": float((kn / CAP_Q).max()),
    }

    rep["v"] = {
        "max": float(vn.max()), "median": float(np.median(vn)),
        "sqrt_hd": float(np.sqrt(128.0)),
        "max_rel_err_vs_sqrt_hd": float(np.abs(vn - np.sqrt(128.0)).max() / np.sqrt(128.0)),
    }

    # --- bias table: row 1024 is the ggml_pad zero row in the reference
    row1024 = bias[:, :, 1024]
    rep["bias"] = {
        "row1024_absmax": float(np.abs(row1024).max()),
        "row1024_all_zero_1e-7": bool(np.abs(row1024).max() < 1e-7),
        "row1023_absmax": float(np.abs(bias[:, :, 1023]).max()),
        "row0_absmax": float(np.abs(bias[:, :, 0]).max()),
        "row_d_absmax_first8": [float(np.abs(bias[:, :, d]).max()) for d in range(8)],
        "global_absmax": float(np.abs(bias).max()),
    }

    # --- index: which table row does the reference use at each distance?
    # index[t, key] is the row; key <= qpos[t].  d = qpos - key.
    d_all = (qpos[:, None] - np.arange(16384)[None, :])
    valid = d_all >= 0
    old = valid & (d_all > 1100)
    rows_old = np.unique(idx[old])
    rep["index"] = {
        "unique_values_at_d_gt_1100": [int(x) for x in rows_old[:16]],
        "n_unique_at_d_gt_1100": int(rows_old.size),
        "max_index": int(idx[valid].max()),
        "min_index": int(idx[valid].min()),
        "check_index_eq_min_d_1024_frac": float(
            (idx[valid] == np.minimum(d_all[valid], 1024)).mean()),
        "check_index_eq_min_d_1023_frac": float(
            (idx[valid] == np.minimum(d_all[valid], 1023)).mean()),
        "index_at_d_0": int(idx[0, qpos[0]]),
        "index_at_d_1": int(idx[0, qpos[0] - 1]),
    }

    # --- what the engine does: zero bias at d >= 1024.  Reference row at
    # d >= 1024 is row 1024 = 0, so the two agree iff row1024 == 0.
    rep["engine_vs_ref_bias"] = {
        "engine_zero_for_d_ge_1024": True,
        "ref_row1024_is_zero": rep["bias"]["row1024_all_zero_1e-7"],
        "agrees": bool(rep["bias"]["row1024_all_zero_1e-7"]),
    }

    # --- how much of the bias mass is inside the window at 16K?
    # For query t the reference uses rows min(d,1024); count fraction of keys
    # with d < 1024 among valid keys.
    frac_in = [float((d_all[t][valid[t]] < 1024).mean()) for t in range(96)]
    rep["window"] = {
        "frac_valid_keys_with_d_lt_1024_mean": float(np.mean(frac_in)),
        "frac_valid_keys_with_d_lt_1024_min": float(np.min(frac_in)),
        "frac_valid_keys_with_d_lt_1024_max": float(np.max(frac_in)),
    }

    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(rep, f, indent=2)

    lines = []
    lines.append(f"dump {DUMP}  qpos {qpos[0]}..{qpos[-1]}  tau {tau[0]:.4f}..{tau[-1]:.4f}")
    for name in ("q", "k", "v"):
        lines.append(f"{name}: " + "  ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in rep[name].items()))
    lines.append("bias: " + "  ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in rep["bias"].items()))
    lines.append("index: " + "  ".join(f"{k}={v}" for k, v in rep["index"].items()))
    lines.append("window: " + "  ".join(f"{k}={v:.6g}" for k, v in rep["window"].items()))
    txt = "\n".join(lines) + "\n"
    with open(f"{OUT}/summary.txt", "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
