#!/usr/bin/env python3
"""Row-norm profile of the q4 K/V that is actually stored in a 48-slot checkpoint.

The reference layer-5 dump (results/raw/kv16-16k/dump, f16) is post-clip:
K rows have norm 22.6274 (96.1% at the cap, max 22.634), V rows 11.3137.
The engine stores K and V as q4_0: [kv_head][max_keys][4 blocks][d:f16 + 16 qs].

So dequantising a checkpoint's K plane must reproduce that profile. A K plane
written without the clip, with a wrong scale, a wrong layout, or a wrong q4
nibble order does not.

Usage: qk_cap_ckpt_norms.py <kv48-tag-s05.bin> [more files]
"""
import os
import struct
import sys

import numpy as np

OUT = "results/raw/qk-cap"
HD = 128
NKV = 8
HIST = 3 * 1024 * 4 * 2 + 3 * 2304 * 4 * 2  # hist_k, hist_v, hist_post, hist_ffn = 79872
CAP = 22.627416610717773


def read_slot(path):
    b = open(path, "rb").read()
    assert b[0:8] == b"INKP48\x00\x00", (path, b[0:8])
    wht = struct.unpack_from("<I", b, 24)[0]
    total = struct.unpack_from("<Q", b, 8)[0]
    p = b[32:]
    assert len(p) == total, (path, len(p), total)
    for hist in (HIST, 0):
        if (len(p) - hist) % (2 * NKV * 80) == 0:
            old_max = (len(p) - hist) // (2 * NKV * 80)
            if 32 + 2 * NKV * old_max * 80 + hist == len(b):
                break
    else:
        raise AssertionError((path, "no stride fits"))
    k = np.frombuffer(p[: NKV * old_max * 80], dtype=np.uint8).reshape(NKV, old_max, 4, 20)
    v = np.frombuffer(p[NKV * old_max * 80: 2 * NKV * old_max * 80], dtype=np.uint8).reshape(NKV, old_max, 4, 20)
    return wht, old_max, k, v


def deq_q4(rows):
    """rows: [kv, n, 4, 20] uint8 -> [kv, n, 128] f32, ggml q4_0 block."""
    d = rows[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]  # low half of word 0
    qs = rows[..., 2:18].reshape(rows.shape[0], rows.shape[1], 4, 16)
    lo = (qs & 0x0F).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    # bytes b0..b15 hold dims 0..15 (low) and 16..31 (high)
    out = np.empty((rows.shape[0], rows.shape[1], 4, 32), dtype=np.float32)
    out[..., 0:16] = lo
    out[..., 16:32] = hi
    out = (out - 8.0) * d[..., None]
    return out.reshape(rows.shape[0], rows.shape[1], 128)


def stats(name, x, cap):
    n = np.linalg.norm(x.astype(np.float64), axis=-1)
    zero = n < 1e-6
    v = n[~zero]
    return (f"{name}: rows {n.size} zero {zero.sum()} valid {v.size} "
            f"max {v.max():.4f} median {np.median(v):.4f} "
            f"p01 {np.percentile(v,1):.4f} p99 {np.percentile(v,99):.4f} "
            f"at_cap(0.99) {100*(v >= 0.99*cap).mean():.2f}% "
            f"over_cap(1.01) {100*(v > 1.01*cap).mean():.3f}% max/cap {v.max()/cap:.5f}")


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = []
    for path in sys.argv[1:]:
        wht, n, k, v = read_slot(path)
        # sample every 64th key to bound memory/time; all 8 heads
        step = max(1, n // 2048)
        kk = deq_q4(k[:, ::step])
        vv = deq_q4(v[:, ::step])
        lines.append(f"{os.path.basename(path)} wht={wht} keys={n} sampled={kk.shape[1]} "
                     f"h={os.path.getsize(path)}")
        lines.append("  " + stats("K", np.moveaxis(kk, 0, 1), CAP))
        lines.append("  " + stats("V", np.moveaxis(vv, 0, 1), np.sqrt(HD)))
        # norm of the first 64 keys (the document head) and the last 64
        kf = deq_q4(k[:, :64]); kl = deq_q4(k[:, max(0, n - 64):])
        lines.append(f"  first64 K norm median {np.median(np.linalg.norm(kf,axis=-1)):.3f}; "
                     f"last64 K norm median {np.median(np.linalg.norm(kl,axis=-1)):.3f}")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/ckpt_norms.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
