#!/usr/bin/env python3
"""CPU-only proof of the --decode NaN source (2026-11-29).

The 48-slot checkpoint stores, per global (non-shared) layer,
  [kcache, vcache, hist_k, hist_v, hist_post, hist_ffn]
and nothing in the file records the cache width. `load_parts` never checks
that the target buffers sum to the payload length, so a decode launched with a
different KV geometry loads the last four (f32 history) parts from raw q4 KV
bytes. This script reproduces the offsets the GPU would use and counts how many
f32 words in the history buffers are NaN/inf. One NaN in hist_post is enough to
poison the depth mix, the output norm, and all 200,058 logits.

Usage: python scripts/ckpt-nan-proof.py [tag]
"""

import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "results", "raw", "prefill-chain")
NKV = 8
HIST = 2 * (3 * 1024 * 4) + 2 * (3 * 2304 * 4)  # hist_k + hist_v + hist_post + hist_ffn


def payload(name):
    with open(os.path.join(CKPT, name), "rb") as f:
        b = f.read()
    assert b[0:8] == b"INKP48\0\0", name
    total = struct.unpack_from("<Q", b, 8)[0]
    assert total == len(b) - 32, name
    return b[32:]


def f32_stats(seg):
    nan = inf = 0
    for i in range(len(seg) // 4):
        v = struct.unpack_from("<f", seg, i * 4)[0]
        if v != v:
            nan += 1
        elif v in (float("inf"), float("-inf")):
            inf += 1
    return nan, inf, len(seg) // 4


def simulate(tag, cache_keys, label):
    p = payload(f"kv48-{tag}-s05.bin")
    kc = NKV * cache_keys * 80
    parts = [("kcache", kc), ("vcache", kc),
             ("hist_k", 3 * 1024 * 4), ("hist_v", 3 * 1024 * 4),
             ("hist_post", 3 * 2304 * 4), ("hist_ffn", 3 * 2304 * 4)]
    want = sum(n for _, n in parts)
    if want > len(p):
        print(f"{label}\n  tag={tag} cache_keys={cache_keys} load={want} B payload={len(p)} B: "
              f"OVERFLOW (Rust would panic on the short payload)\n")
        return -1
    fit = "exact fit" if want == len(p) else "silently truncates"
    print(f"{label}\n  tag={tag} cache_keys={cache_keys} load={want} B payload={len(p)} B: {fit}")
    off = 0
    bad = 0
    for name, n in parts:
        seg = p[off:off + n]
        if name.startswith("hist"):
            nan, inf, cnt = f32_stats(seg)
            bad += nan + inf
            print(f"  {name:9} @ {off:>10}  f32 nan={nan:5}/{cnt:<5} inf={inf:3}")
        else:
            print(f"  {name:9} @ {off:>10}  q4 KV bytes (NaN not representable)")
        off += n
    print(f"  non-finite history words: {bad}\n")
    return bad


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "c30"
    # Geometry of the tag itself, read from the global-layer slot.
    p = payload(f"kv48-{tag}-s05.bin")
    ck = (len(p) - HIST) // 2 // (NKV * 80)
    bad_ok = simulate(tag, ck, "CONTROL: checkpoint geometry (what decode now uses)")
    # What main() used to allocate: max_keys = max(--ctx, 2*--chunk) with chunk 16384.
    bad_ctx64 = simulate(tag, 32768, "BUG: --ctx 64/256/1024/4096, default max_keys = 2*chunk")
    bad_499995 = simulate(tag, 499995, "BUG: --ctx 499995, default max_keys (no --max-keys)")
    print(f"gate: control must be 0 non-finite ({bad_ok}); bug cases: {bad_ctx64}, {bad_499995}")
    return 0 if bad_ok == 0 and bad_ctx64 > 0 and bad_499995 > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
