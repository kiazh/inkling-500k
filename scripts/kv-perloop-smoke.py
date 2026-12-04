"""Smoke: qdump + q16d3 q4 K/V sanity for the per-loop cell probe.

Checks, no big matmuls:
  - QDMP1 header, slot layers, per-slot query RMS
  - 80 B q4 row decode: K/V RMS, score std with SCALE=1/sqrt(128)
  - sequence starts from the qdump log, and that they sum to n_tok
"""
import os
import re
import struct

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QD = os.path.join(ROOT, "results/raw/sel-fit/qdump-16k-q16d1.bin")
CKPT = os.path.join(ROOT, "results/raw/prefill-chain")
LOG = os.path.join(ROOT, "results/raw/sel-fit/qdump-16k.log")
NKV, NH, HD = 8, 24, 128
SCALE = 1.0 / np.sqrt(128.0)


def q4_dec(row):
    out = np.empty(128, np.float32)
    for b in range(4):
        d = np.frombuffer(row[b * 20:b * 20 + 2], dtype="<f2")[0].astype(np.float32)
        q = np.frombuffer(row[b * 20 + 2:b * 20 + 18], dtype=np.uint8)
        out[b * 32:b * 32 + 16] = d * ((q & 15).astype(np.float32) - 8)
        out[b * 32 + 16:b * 32 + 32] = d * ((q >> 4).astype(np.float32) - 8)
    return out


def load_q4(slot):
    b = open(os.path.join(CKPT, f"kv48-q16d3-s{slot:02}.bin"), "rb").read()
    assert b[:8] == b"INKP48\0\0"
    payload = b[32:]
    hist = 12288 + 12288 + 27648 + 27648
    kv = (len(payload) - hist) // 2 if (len(payload) - hist) % (2 * NKV * 80) == 0 else len(payload) // 2
    maxk = kv // (NKV * 80)
    K = np.empty((NKV, maxk, 128), np.float32)
    V = np.empty((NKV, maxk, 128), np.float32)
    for h in range(NKV):
        for t in range(maxk):
            K[h, t] = q4_dec(payload[(h * maxk + t) * 80:(h * maxk + t + 1) * 80])
            V[h, t] = q4_dec(payload[kv + (h * maxk + t) * 80:kv + (h * maxk + t + 1) * 80])
    return K, V


b = open(QD, "rb").read()
assert b[:8] == b"QDMP1\0\0\0"
ns, nh, hd, nqt = struct.unpack_from("<4I", b, 8)
layers = list(struct.unpack_from(f"<{ns}I", b, 24))
doff = 24 + 4 * ns
Qf = np.frombuffer(b, dtype="<f4", count=nqt * ns * nh * hd, offset=doff).reshape(nqt, ns, nh, hd)
print(f"qdump: slots {ns} heads {nh} dim {hd} tokens {nqt} layers {layers} bytes {len(b)}")
print(f"  expected bytes {doff + nqt*ns*nh*hd*4}  match {len(b) == doff + nqt*ns*nh*hd*4}")
for sl in range(ns):
    q = Qf[:, sl]
    print(f"  slot {sl} layer {layers[sl]:2d}: rms {np.sqrt((q*q).mean()):.4f} "
          f"absmax {np.abs(q).max():.3f} nz {np.mean(q != 0):.3f}")

# sequence starts: log lines "== qN/20 ... (NN tokens, pos 16384) ==", 160 decode each
pat = re.compile(r"== q\d+/20 .*?\((\d+) tokens, pos (\d+)\) ==")
qlen = [int(m.group(1)) for m in pat.finditer(open(LOG, encoding="utf-8", errors="replace").read())]
print("questions:", len(qlen), "q tokens:", qlen, "sum", sum(qlen) + 160 * len(qlen))
starts = np.cumsum([0] + [x + 160 for x in qlen])[:-1]
print("starts:", starts.tolist())
print("last + len:", int(starts[-1] + qlen[-1] + 160), "n_tok", nqt)

# KV sanity on layer 11
for layer, slot in [(11, 2), (17, 5)]:
    K, V = load_q4(layer)
    print(f"layer {layer} slot {slot}: K shape {K.shape} rms {np.sqrt((K*K).mean()):.4f} "
          f"absmax {np.abs(K).max():.2f}; V rms {np.sqrt((V*V).mean()):.4f} absmax {np.abs(V).max():.2f}")
    # score std for 8 tokens / 4 kv heads
    kk = 4
    s = SCALE * np.einsum("thd,hd->th", Qf[:8, slot].reshape(8, 8, 3, 128)[:, :kk].reshape(-1, 128),
                          K[:kk].reshape(-1, 128).T)
    print(f"  score probe (8 tok x {kk} kv x 3 qh x 16384 keys): std {s.std():.3f} absmax {np.abs(s).max():.2f}")
