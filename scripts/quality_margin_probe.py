#!/usr/bin/env python3
"""Quick probe: does qdump-500k-k slot 7 (c30, layer 23) reproduce the
published attn_geometry means, and what do the K per-channel stats look like?

CPU only, read-only. 8 queries, one pass over the far 498,971 keys.
"""
import os
import struct
import sys
import time

import numpy as np

QDUMP = "results/raw/sel-fit/qdump-500k-k.bin"
KDIR = "results/raw/prefill-chain"
HD = 128
NKV = 8
TAU = 1.0 + 0.1 * np.log(500_000 / 8192.0)
CHUNK = 1 << 16
SLOT = 7


def load_q(path, slot):
    b = open(path, "rb").read()
    assert b[0:8] == b"QDMP1\x00\x00\x00", b[0:8]
    g = lambda i: int.from_bytes(b[8 + i * 4:12 + i * 4], "little")
    n_slots, nh, hd, n_tok = g(0), g(1), g(2), g(3)
    ho = 24 + n_slots * 4
    d = np.frombuffer(b[ho:], dtype=np.float32).reshape(n_tok, n_slots, nh, hd)
    return d[:, slot]


class KPlane:
    def __init__(self, path):
        b = open(path, "rb").read(32)
        total = struct.unpack_from("<Q", b, 8)[0]
        for hist in (79872, 0):
            if (total - hist) % (2 * NKV * 80) == 0:
                n = (total - hist) // (2 * NKV * 80)
                if 32 + 2 * NKV * n * 80 + hist == os.path.getsize(path):
                    break
        self.n = n
        self.a = np.memmap(path, dtype=np.uint8, mode="r", offset=32,
                           shape=(NKV, n, 4, 20))

    def deq(self, head, lo, hi):
        rows = np.array(self.a[head, lo:hi])
        d = rows[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
        qs = rows[..., 2:18]
        out = np.empty((hi - lo, 4, 32), dtype=np.float32)
        out[..., 0:16] = (qs & 0x0F).astype(np.float32)
        out[..., 16:32] = (qs >> 4).astype(np.float32)
        return ((out - 8.0) * d[..., None]).reshape(hi - lo, HD)


def main():
    t0 = time.time()
    qd = load_q(QDUMP, SLOT)
    idx = np.linspace(0, qd.shape[0] - 1, 8).astype(np.int64)
    q = np.ascontiguousarray(qd[idx])
    print(f"q {q.shape} load {time.time()-t0:.2f}s")

    kp = KPlane(f"{KDIR}/kv48-c30-s23.bin")
    far = kp.n - 1024
    print(f"K n={kp.n} far={far}")

    # --- per-channel mean/std and norm on a 32K-key sample, all heads
    samp = np.arange(0, far, max(1, far // 32768))[:32768]
    t1 = time.time()
    mx, sx, nrm = [], [], []
    for kv in range(NKV):
        k = kp.deq(kv, samp[0], samp[-1] + 1)
        mx.append(k.mean(0))
        sx.append(k.std(0))
        nrm.append(np.linalg.norm(k, axis=-1))
    mx, sx = np.array(mx), np.array(sx)
    print(f"channel mean abs mean {np.abs(mx).mean():.4f} median {np.median(np.abs(mx)):.4f}; "
          f"std mean {sx.mean():.4f}; ratio {np.abs(mx).mean()/sx.mean():.4f}")
    print(f"norm median {np.median(np.concatenate(nrm)):.4f} "
          f"p99 {np.percentile(np.concatenate(nrm),99):.4f} "
          f"atcap {np.mean(np.concatenate(nrm) >= 0.99*22.6274):.3f}")
    # linear trend of the per-channel mean over key index (normalised)
    for kv in (0, 7):
        k = kp.deq(kv, 0, far) if False else None
    print(f"stats {time.time()-t1:.2f}s")

    # --- scores, 8 queries, all heads, 3 q heads
    m = np.full((len(idx), 24), -np.inf)
    Z = np.zeros((len(idx), 24))
    top = np.full((len(idx), 24, 2), -np.inf)
    scale = np.float32(1.0 / np.sqrt(HD)) * np.float32(TAU)
    t2 = time.time()
    for lo in range(0, far, CHUNK):
        hi = min(lo + CHUNK, far)
        for kv in range(NKV):
            kb = kp.deq(kv, lo, hi)
            s = (q[:, kv * 3:kv * 3 + 3] @ kb.T) * scale
            for j in range(3):
                h = kv * 3 + j
                sj = s[:, j]
                cm = sj.max(1)
                nm = np.maximum(m[:, h], cm)
                Z[:, h] = Z[:, h] * np.exp(m[:, h] - nm) + np.exp(sj - nm[:, None]).sum(1)
                m[:, h] = nm
                two = np.sort(sj, 1)[:, -2:][:, ::-1]
                old = np.concatenate([top[:, h], two], 1)
                top[:, h] = -np.sort(-old, 1)[:, :2]
    p1 = np.exp(top[:, :, 0] - m) / Z
    gap = top[:, :, 0] - top[:, :, 1]
    H = np.zeros_like(Z)
    # entropy from the full distribution would need another pass; use p1 only here
    print(f"scores {time.time()-t2:.2f}s")
    print(f"p1 mean {p1.mean():.4f} per-head mean {p1.mean(0).mean():.4f}")
    print(f"gap median {np.median(gap):.4f} p10 {np.percentile(gap,10):.4f} "
          f"frac<e {np.mean(gap < 0.2723):.3f}")
    print(f"total {time.time()-t0:.2f}s")


if __name__ == "__main__":
    sys.exit(main())
