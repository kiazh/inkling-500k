#!/usr/bin/env python3
"""Build the SealKV sink sidecar for layer 5 from the f16 reference dump.

The 16K dump (results/raw/kv16-16k/dump) is the first 16,384 tokens of the
500K prompt (the q16d3 prefill log says real token ids 499995, chunk 0), so
its first P K/V rows are the exact pre-quant keys for positions 0..P-1 in both
the 16K and the 500K caches.

Format (little endian):
  "SINK1\\0\\0\\0", u32 p, u32 nkv, u32 hd, u32 layer,
  K f32 [p][nkv][hd], V f32 [p][nkv][hd]

Outputs results/raw/quality-sink/sink-l5-p{P}.bin and a check of the engine
q16d3 / srv30 q4 rows against the sidecar.
"""
import json
import os
import struct
import sys

import numpy as np

OUT = "results/raw/quality-sink"
DUMP = "results/raw/kv16-16k/dump"
KDIR = "results/raw/prefill-chain"
HD = 128
NKV = 8
PS = [16, 128]


def q4_deq_rows(path, p):
    """Dequantise the first p rows of an INKP48 slot (K plane)."""
    b = open(path, "rb").read(32)
    total = struct.unpack_from("<Q", b, 8)[0]
    n = (total - 79872) // (2 * NKV * 80)
    a = np.memmap(path, dtype=np.uint8, mode="r", offset=32,
                  shape=(NKV, n, 4, 20))
    out = np.empty((NKV, p, HD), np.float32)
    for kv in range(NKV):
        rows = np.array(a[kv, :p])
        d = rows[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
        qs = rows[..., 2:18]
        x = np.empty((p, 4, 32), np.float32)
        x[..., 0:16] = (qs & 0x0F)
        x[..., 16:32] = (qs >> 4)
        out[kv] = ((x - 8.0) * d[..., None]).reshape(p, HD)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    k = np.fromfile(f"{DUMP}/l5_k.bin", dtype=np.float16).reshape(-1, NKV, HD)
    v = np.fromfile(f"{DUMP}/l5_v.bin", dtype=np.float16).reshape(-1, NKV, HD)
    rep = {"dump": DUMP, "n_keys": int(k.shape[0]), "ps": PS}
    for p in PS:
        kk = k[:p].astype(np.float32).transpose(1, 0, 2)   # [nkv,p,hd]
        vv = v[:p].astype(np.float32).transpose(1, 0, 2)
        path = f"{OUT}/sink-l5-p{p}.bin"
        with open(path, "wb") as f:
            f.write(b"SINK1\x00\x00\x00")
            f.write(struct.pack("<IIII", p, NKV, HD, 5))
            f.write(kk.astype("<f4").tobytes(order="C"))
            f.write(vv.astype("<f4").tobytes(order="C"))
        rep[f"p{p}"] = {"path": path, "bytes": os.path.getsize(path)}
        # sanity: sidecar K row 0 norm (the f16 dump is post-clip)
        rep[f"p{p}"]["k_norm_first"] = float(np.linalg.norm(kk[:, 0], axis=-1).mean())
        rep[f"p{p}"]["k_norm_mean"] = float(np.linalg.norm(kk, axis=-1).mean())

    # check the engine q4 rows against the sidecar for the same positions
    for tag in ("q16d3", "srv30"):
        path = f"{KDIR}/kv48-{tag}-s05.bin"
        if not os.path.exists(path):
            continue
        q = q4_deq_rows(path, max(PS))
        for p in PS:
            a = q[:, :p].transpose(1, 0, 2)
            ref = k[:p].astype(np.float32)
            na = np.linalg.norm(a, axis=-1)
            nr = np.linalg.norm(ref, axis=-1)
            cos = (a * ref).sum(-1) / np.maximum(na * nr, 1e-12)
            rel = np.linalg.norm(a - ref, axis=-1) / np.maximum(nr, 1e-12)
            rep[f"{tag}_p{p}"] = {
                "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
                "rel_mean_pct": float(100 * rel.mean()),
                "norm_engine": float(na.mean()), "norm_ref": float(nr.mean()),
            }
    json.dump(rep, open(f"{OUT}/sink_sidecar.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    sys.exit(main())
