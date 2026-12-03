#!/usr/bin/env python3
"""Parse serve-500k QDMP1 dumps (post-head_norm dqc) and report row norms.

QDMP1 header: b"QDMP1\\0\\0\\0", u32 n_slots, nh, hd, n_tok, n_slots x u32 layer,
then n_tok x n_slots x nh x hd f32, token-major.

The dump is acts.dqc copied right after the pre-attention block, i.e. after
head_norm mode 0 (per-channel scale + L2 clip to cap_q).  tau is applied later
inside the attention kernel, so a correct engine Q must have norm <= 22.627417.
"""
import json
import os
import sys

import numpy as np

CAP_Q = 22.627416610717773
OUT = "results/raw/qk-cap"


def load(path):
    b = open(path, "rb").read()
    assert b[0:8] == b"QDMP1\x00\x00\x00", (path, b[0:8])
    g = lambda i: int.from_bytes(b[8 + i * 4:12 + i * 4], "little")
    n_slots, nh, hd, n_tok = g(0), g(1), g(2), g(3)
    layers = [int.from_bytes(b[24 + i * 4:28 + i * 4], "little") for i in range(n_slots)]
    ho = 24 + n_slots * 4
    data = np.frombuffer(b[ho:], dtype=np.float32)
    assert data.size == n_tok * n_slots * nh * hd, (data.size, n_tok * n_slots * nh * hd)
    return n_slots, nh, hd, n_tok, layers, data.reshape(n_tok, n_slots, nh, hd)


def stats(a):
    return {
        "n_rows": int(a.size),
        "max": float(a.max()),
        "min": float(a.min()),
        "median": float(np.median(a)),
        "p01": float(np.percentile(a, 1)),
        "p99": float(np.percentile(a, 99)),
        "p999": float(np.percentile(a, 99.9)),
        "frac_at_cap_0.999": float((a >= 0.999 * CAP_Q).mean()),
        "frac_at_cap_0.9999": float((a >= 0.9999 * CAP_Q).mean()),
        "frac_over_cap_1.0001": float((a > 1.0001 * CAP_Q).mean()),
        "max_over_cap": float(a.max() / CAP_Q),
        "n_over_cap_1pct": int((a > 1.01 * CAP_Q).sum()),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    paths = sys.argv[1:] or [
        "results/raw/sel-fit/qdump-16k-q16d1.bin",
        "results/raw/sel-fit/qdump-500k-c30.bin",
        "results/raw/sel-fit/qdump-500k-fit.bin",
        "results/raw/sel-fit/qdump-128k-l5.bin",
    ]
    rep = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        n_slots, nh, hd, n_tok, layers, d = load(p)
        norms = np.linalg.norm(d.astype(np.float64), axis=-1)  # [tok, slot, head]
        r = {"n_slots": n_slots, "nh": nh, "hd": hd, "n_tok": n_tok, "layers": layers,
             "bytes": os.path.getsize(p)}
        r.update(stats(norms.reshape(-1)))
        # worst row location
        flat = norms.reshape(-1)
        i = int(flat.argmax())
        r["worst"] = {"tok": i // (n_slots * nh), "slot": (i // nh) % n_slots,
                      "head": i % nh, "norm": float(flat[i])}
        rep[os.path.basename(p)] = r
    with open(f"{OUT}/engine_qnorms.json", "w") as f:
        json.dump(rep, f, indent=2)
    lines = []
    for k, r in rep.items():
        lines.append(f"{k}: slots={r['n_slots']} layers={r['layers']} tok={r['n_tok']} "
                     f"max={r['max']:.4f} (x{r['max_over_cap']:.6f} cap) median={r['median']:.4f} "
                     f"p99.9={r['p999']:.4f} at_cap={r['frac_at_cap_0.9999']*100:.2f}% "
                     f"over1.01={r['n_over_cap_1pct']} worst={r['worst']}")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/engine_qnorms.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
