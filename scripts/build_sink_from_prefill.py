#!/usr/bin/env python3
"""Build the SealKV sink sidecars from the 128-token prefill dump.

`prefill-chain --ids fixtures/prompt-128.ids --visits48` with
INKLING_VISDUMP=<pref> and INKLING_SINKROWS=128 writes
  <pref>.v{vi:02}.sink_k.f32  [128][8][128] f32
  <pref>.v{vi:02}.sink_v.f32  [128][8][128] f32
for every visit.  Visits 0/1/2/7 are the global slots for layers 5/11/17/23
(visits 3-6 repeat layers 11/17 and are ignored).

Output: results/raw/quality-sink/sink-l{L}-p{P}.bin in the engine format
[8][P][128] f32 K then V (header "SINK1\\0\\0\\0", p, nkv, hd, layer).
"""
import json
import os
import struct
import sys

import numpy as np

ROOT = "results/raw/quality-sink"
PREF = f"{ROOT}/sink128"
HD = 128
NKV = 8
VISIT_LAYER = {5: 5}
P = 128


def main():
    rep = {"pref": PREF, "p": P, "slots": {}}
    for vi, layer in VISIT_LAYER.items():
        kp = f"{PREF}.v{vi:02}.sink_k.f32"
        vp = f"{PREF}.v{vi:02}.sink_v.f32"
        if not os.path.exists(kp):
            rep["slots"][layer] = {"error": f"missing {kp}"}
            continue
        k = np.fromfile(kp, dtype=np.float32).reshape(-1, NKV, HD)[:P]
        v = np.fromfile(vp, dtype=np.float32).reshape(-1, NKV, HD)[:P]
        kk = np.ascontiguousarray(k.transpose(1, 0, 2))   # [nkv][p][hd]
        vv = np.ascontiguousarray(v.transpose(1, 0, 2))
        path = f"{ROOT}/sink-l{layer}-p{P}.bin"
        with open(path, "wb") as f:
            f.write(b"SINK1\x00\x00\x00")
            f.write(struct.pack("<IIII", P, NKV, HD, layer))
            f.write(kk.astype("<f4").tobytes(order="C"))
            f.write(vv.astype("<f4").tobytes(order="C"))
        rep["slots"][layer] = {
            "path": path, "bytes": os.path.getsize(path),
            "k_norm_mean": float(np.linalg.norm(kk, axis=-1).mean()),
            "v_norm_mean": float(np.linalg.norm(vv, axis=-1).mean()),
        }
    # cross-check the engine q16d3/srv30 q4 rows against the new sidecar
    for tag in ("q16d3", "srv30"):
        p = f"results/raw/prefill-chain/kv48-{tag}-s05.bin"
        if not os.path.exists(p):
            continue
        b = open(p, "rb").read(32)
        total = struct.unpack_from("<Q", b, 8)[0]
        n = (total - 79872) // (2 * NKV * 80)
        a = np.memmap(p, dtype=np.uint8, mode="r", offset=32,
                      shape=(NKV, n, 4, 20))
        q = np.empty((NKV, P, HD), np.float32)
        for kv in range(NKV):
            rows = np.array(a[kv, :P])
            d = rows[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
            qs = rows[..., 2:18]
            x = np.empty((P, 4, 32), np.float32)
            x[..., 0:16] = (qs & 0x0F)
            x[..., 16:32] = (qs >> 4)
            q[kv] = ((x - 8.0) * d[..., None]).reshape(P, HD)
        sk = f"{ROOT}/sink-l5-p{P}.bin"
        raw = open(sk, "rb").read()
        ref = np.frombuffer(raw[24:24 + P * NKV * HD * 4], dtype="<f4").reshape(NKV, P, HD)
        na = np.linalg.norm(q, axis=-1)
        nr = np.linalg.norm(ref, axis=-1)
        cos = (q * ref).sum(-1) / np.maximum(na * nr, 1e-12)
        rel = np.linalg.norm(q - ref, axis=-1) / np.maximum(nr, 1e-12)
        rep[f"{tag}_l5_cos"] = {"mean": float(cos.mean()), "min": float(cos.min()),
                                "rel_pct": float(100 * rel.mean())}
    json.dump(rep, open(f"{ROOT}/sink_sidecar_prefill.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    sys.exit(main())
