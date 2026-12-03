#!/usr/bin/env python3
"""Pre-QA checkpoint guard: is `<tag>` a complete ctx-key image, or a chunk image?

The srv31 incident: prefill-chain writes the *whole* kcache at every checkpoint
(save_parts, prefill-chain.rs:3763), so a chunk-0 save is a full-size file whose
rows past `chunk` are zero. The loader infers the stride from the file size
(serve-500k.rs:609-611), so it cannot tell a chunk image from a full one. The QA
then attends over 483,611 zero keys and reports a retrieval failure that belongs
to the file, not the model.

This guard reads the K plane's valid prefix for every slot and refuses a tag
whose global slots are not full. Cost: a bisection per slot, ~1 s, a few MB.

    .\\.venv-scraper\\Scripts\\python.exe scripts/quality_ckpt_guard.py c30 --ctx 499995
    .\\.venv-scraper\\Scripts\\python.exe scripts/quality_ckpt_guard.py srv128 --ctx 131072

Exit 0 = PASS, 2 = FAIL (do not run QA), 1 = usage/IO error.
"""
import argparse
import os
import sys

import numpy as np

DIR = "results/raw/prefill-chain"
NKV = 8
HIST = 79_872
CHUNK = 16_384


def read_slot(path):
    with open(path, "rb") as f:
        h = f.read(32)
    assert h[0:8] == b"INKP48\x00\x00", f"{path}: bad magic"
    total = int.from_bytes(h[8:16], "little")
    for hist in (HIST, 0):
        if (total - hist) % (2 * NKV * 80) == 0:
            n = (total - hist) // (2 * NKV * 80)
            if 32 + 2 * NKV * n * 80 + hist == os.path.getsize(path):
                return n, hist
    raise AssertionError(f"{path}: no stride fits")


def valid_prefix(path, n):
    a = np.memmap(path, dtype=np.uint8, mode="r", offset=32, shape=(NKV, n, 4, 20))

    def ok(i):
        return bool((a[:, i, :, 0:2].copy().view(np.uint16)[..., 0] != 0).all())

    lo, hi = 0, n - 1
    if ok(0) and ok(n - 1):
        return n
    if not ok(0):
        return 0
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            lo = mid + 1
        else:
            hi = mid
    return lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--slots", default="0,5,11,17,23")
    args = ap.parse_args()
    slots = [int(s) for s in args.slots.split(",")]
    ok = True
    print(f"tag {args.tag}  ctx {args.ctx}")
    for s in slots:
        name = f"{DIR}/kv48-{args.tag}-s{s:02d}.bin"
        if not os.path.exists(name):
            print(f"  s{s:02d}: MISSING")
            ok = False
            continue
        n, hist = read_slot(name)
        if s == 0:  # SWA ring: full by design, 1,088 keys
            v = valid_prefix(name, n)
            good = v == n
            print(f"  s{s:02d}: SWA ring keys {n} valid {v} {'PASS' if good else 'FAIL'}")
            ok &= good
            continue
        v = valid_prefix(name, n)
        if v >= args.ctx:
            good = True
            pad = "" if v == n else f"  (+{n - v} allocation-pad rows, harmless)"
            print(f"  s{s:02d}: keys {n} valid_prefix {v} PASS{pad}")
        else:
            good = False
            note = f"  <- chunk image ({(v // CHUNK)} x {CHUNK} + {v % CHUNK})"
            print(f"  s{s:02d}: keys {n} valid_prefix {v} FAIL (ctx {args.ctx}){note}")
        ok &= good
    print("PASS" if ok else "FAIL: do not run QA on this tag")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
