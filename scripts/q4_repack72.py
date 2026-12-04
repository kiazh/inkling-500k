#!/usr/bin/env python
"""80 B -> 72 B q4 row repack: bit-exactness on a real checkpoint slot (numpy).

The engine's q4 row is 4 blocks x 5 u32 = 20 u32 = 80 B.  Block b is
  w0 = [f16 scale | 2 B of nibbles]   w1..w4 = 16 B of nibbles (last 2 B unused)
so 2 B per block (8 B per row) are never read (attn_scores.comp:53,
attn_vsum.comp:77).  The packed row is 18 u32 = 72 B:
  u32[0] = f16(s0) | f16(s1)<<16     u32[1] = f16(s2) | f16(s3)<<16
  u32[2 + 4b .. 2 + 4b + 3] = the block's 16 nibble bytes, same order
The nibble byte sequence is unchanged, so the shader arithmetic (dot order,
scale, codes) is identical; only the address changes.

Usage: python scripts/q4_repack72.py [--slot ...] [--rows N]
"""
import argparse
import os
import struct
import sys
import time

import numpy as np


def pack_rows(rows):
    """rows: (n,80) uint8 -> (n,72) uint8."""
    n = rows.shape[0]
    out = np.empty((n, 72), np.uint8)
    out[:, 0:8] = rows[:, [0, 1, 20, 21, 40, 41, 60, 61]]
    for b in range(4):
        o = b * 20
        out[:, 8 + b * 16: 8 + b * 16 + 16] = np.concatenate(
            [rows[:, o + 2:o + 4], rows[:, o + 4:o + 18]], axis=1)
    return out


def unpack_rows(q):
    """q: (n,72) uint8 -> (n,80) uint8 with the 8 padding bytes zero."""
    n = q.shape[0]
    out = np.zeros((n, 80), np.uint8)
    for b in range(4):
        o = b * 20
        out[:, o:o + 2] = q[:, b * 2: b * 2 + 2]
        nib = q[:, 8 + b * 16: 8 + b * 16 + 16]
        out[:, o + 2:o + 4] = nib[:, 0:2]
        out[:, o + 4:o + 8] = nib[:, 2:6]
        out[:, o + 8:o + 12] = nib[:, 6:10]
        out[:, o + 12:o + 16] = nib[:, 10:14]
        out[:, o + 16:o + 18] = nib[:, 14:16]
    return out


def load_parts(path):
    raw = open(path, "rb").read()
    assert raw[:6] == b"INKP48", raw[:8]
    wht = struct.unpack_from("<I", raw, 24)[0]
    payload = raw[32:]
    hist = 12288 + 12288 + 27648 + 27648
    if len(payload) > hist and (len(payload) - hist) % (2 * 8 * 80) == 0:
        payload = payload[:len(payload) - hist]
    assert len(payload) % (2 * 8 * 80) == 0, len(payload)
    kv = len(payload) // 2
    return payload[:kv], payload[kv:], kv // (8 * 80), wht


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", default=r"results\raw\prefill-chain\kv48-srv30-s05.bin")
    ap.add_argument("--rows", type=int, default=0, help="0 = all rows")
    a = ap.parse_args()
    t0 = time.time()
    Kb, Vb, maxk, wht = load_parts(a.slot)
    print(f"slot {a.slot}: maxk {maxk} wht {wht} K {len(Kb)} B V {len(Vb)} B", flush=True)
    nrow = (maxk * 8) if a.rows == 0 else min(a.rows, maxk * 8)
    bad = 0
    for sec, name in ((Kb, "K"), (Vb, "V")):
        rows = np.frombuffer(sec, np.uint8, count=nrow * 80).reshape(nrow, 80)
        t = time.time()
        q = pack_rows(rows)
        back = unpack_rows(q)
        ref = rows.copy()
        for b in range(4):
            ref[:, b * 20 + 18:b * 20 + 20] = 0          # the 8 padding bytes
        d = int((back != ref).sum())
        bad += d
        print(f"  {name}: {nrow} rows, 72 B = {q.shape[1]} B, packing "
              f"{time.time()-t:.1f}s, differing bytes {d}", flush=True)
        del rows, q, back, ref
    print(f"total differing bytes {bad} over {2*nrow} rows", flush=True)
    # byte arithmetic (audit §5.2): 8 B x 8 kv x (maxk x 8 visits + 1024 x 40) x 2 tensors
    for ctx, mk in ((500114, 500507), (131072, 131072), (16384, 16384)):
        g = 8 * 8 * mk * 2 * 8
        s = 8 * 8 * 1024 * 40 * 2
        print(f"  ctx {ctx:>6}: global {g/1e9:.3f} + swa {s/1e9:.3f} = "
              f"{(g+s)/1e9:.3f} GB/token saved; {(g+s)/1e9/237*1000:.2f} ms at 237 GB/s",
              flush=True)
    print(f"done [{time.time()-t0:.0f}s]", flush=True)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

