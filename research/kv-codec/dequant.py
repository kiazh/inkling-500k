"""GGUF attention-tensor dequant, ported from llama.cpp ggml-quants.c.

The Unsloth dynamic quant uses different types per layer. From the tensor
header (not assumed):
  type 8  Q8_0  : 32 values / 34 B
  type 12 Q4_K  : 256 values / 144 B
  type 13 Q5_K  : 256 values / 176 B
  type 14 Q6_K  : 256 values / 210 B

Reference functions:
  dequantize_row_q4_K  ggml-quants.c:1539
  dequantize_row_q5_K  ggml-quants.c:1741
  dequantize_row_q6_K  ggml-quants.c:1949
  get_scale_min_k4     ggml-quants.c (static inline)
  dequantize_row_q8_0  ggml-quants.c
"""
import numpy as np

QK_K = 256
BLOCK_BYTES = {8: 34, 12: 144, 13: 176, 14: 210}
BLOCK_VALS = {8: 32, 12: QK_K, 13: QK_K, 14: QK_K}
TYPE_NAME = {8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
             11: "Q3_K", 16: "IQ2_XXS", 18: "IQ3_XXS"}


def _f16(a):
    return a.copy().view(np.float16).astype(np.float32)


def deq_q8_0(raw):
    nblk = raw.shape[0] // 34
    a = raw.reshape(nblk, 34)
    d = _f16(a[:, 0:2])
    q = a[:, 2:34].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(-1, 32)


def _gsm(j, q):
    """get_scale_min_k4 for a vector of blocks. q: [n,12] uint8."""
    if j < 4:
        return (q[:, j] & 63).astype(np.float32), (q[:, j + 4] & 63).astype(np.float32)
    sc = ((q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4)).astype(np.float32)
    m = ((q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)).astype(np.float32)
    return sc, m


def deq_q4_K(raw):
    nblk = raw.shape[0] // 144
    a = raw.reshape(nblk, 144)
    d = _f16(a[:, 0:2]); dmin = _f16(a[:, 2:4])
    scales = a[:, 4:16]
    qs = a[:, 16:144].reshape(nblk, 4, 32)
    out = np.empty((nblk, 256), np.float32)
    for g in range(4):
        sc1, m1 = _gsm(2 * g, scales)
        sc2, m2 = _gsm(2 * g + 1, scales)
        lo = (qs[:, g, :] & 0xF).astype(np.float32)
        hi = (qs[:, g, :] >> 4).astype(np.float32)
        out[:, g * 64:g * 64 + 32] = d * sc1[:, None] * lo - dmin * m1[:, None]
        out[:, g * 64 + 32:g * 64 + 64] = d * sc2[:, None] * hi - dmin * m2[:, None]
    return out


def deq_q5_K(raw):
    nblk = raw.shape[0] // 176
    a = raw.reshape(nblk, 176)
    d = _f16(a[:, 0:2]); dmin = _f16(a[:, 2:4])
    scales = a[:, 4:16]
    qh = a[:, 16:48]
    qs = a[:, 48:176].reshape(nblk, 4, 32)
    out = np.empty((nblk, 256), np.float32)
    for g in range(4):
        u1 = 1 << (2 * g); u2 = 2 << (2 * g)
        sc1, m1 = _gsm(2 * g, scales)
        sc2, m2 = _gsm(2 * g + 1, scales)
        lo = (qs[:, g, :] & 0xF).astype(np.float32) + np.where(qh & u1, 16.0, 0.0)
        hi = (qs[:, g, :] >> 4).astype(np.float32) + np.where(qh & u2, 16.0, 0.0)
        out[:, g * 64:g * 64 + 32] = d * sc1[:, None] * lo - dmin * m1[:, None]
        out[:, g * 64 + 32:g * 64 + 64] = d * sc2[:, None] * hi - dmin * m2[:, None]
    return out


def deq_q6_K(raw):
    nblk = raw.shape[0] // 210
    a = raw.reshape(nblk, 210)
    ql = a[:, 0:128].reshape(nblk, 2, 64)
    qh = a[:, 128:192].reshape(nblk, 2, 32)
    sc = a[:, 192:208].copy().view(np.int8).reshape(nblk, 2, 8).astype(np.float32)
    d = _f16(a[:, 208:210])
    out = np.empty((nblk, 256), np.float32)
    for h in range(2):
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[:, h, l] & 0xF).astype(np.int16) |
                  (((qh[:, h, l] >> 0) & 3).astype(np.int16) << 4)).astype(np.float32) - 32.0
            q2 = ((ql[:, h, l + 32] & 0xF).astype(np.int16) |
                  (((qh[:, h, l] >> 2) & 3).astype(np.int16) << 4)).astype(np.float32) - 32.0
            q3 = ((ql[:, h, l] >> 4).astype(np.int16) |
                  (((qh[:, h, l] >> 4) & 3).astype(np.int16) << 4)).astype(np.float32) - 32.0
            q4 = ((ql[:, h, l + 32] >> 4).astype(np.int16) |
                  (((qh[:, h, l] >> 6) & 3).astype(np.int16) << 4)).astype(np.float32) - 32.0
            b = h * 128
            out[:, b + l + 0] = d[:, 0] * sc[:, h, is_ + 0] * q1
            out[:, b + l + 32] = d[:, 0] * sc[:, h, is_ + 2] * q2
            out[:, b + l + 64] = d[:, 0] * sc[:, h, is_ + 4] * q3
            out[:, b + l + 96] = d[:, 0] * sc[:, h, is_ + 6] * q4
    return out


def dequant(raw, dims, typ, name="", gate=True):
    """raw: bytes of one tensor. dims = [ne0, ne1] (ggml order). -> [ne1,ne0]."""
    ne0, ne1 = dims[0], dims[1]
    if typ not in BLOCK_BYTES:
        raise ValueError(f"{name}: unsupported ggml_type {typ}")
    nval = ne0 * ne1
    nblk = nval // BLOCK_VALS[typ]
    need = nblk * BLOCK_BYTES[typ]
    if len(raw) != need:
        raise ValueError(f"{name}: {len(raw)} bytes vs expected {need} "
                         f"for type {typ} dims {dims}")
    fn = {8: deq_q8_0, 12: deq_q4_K, 13: deq_q5_K, 14: deq_q6_K}[typ]
    out = fn(np.frombuffer(raw, np.uint8))
    W = out.reshape(ne1, ne0).astype(np.float32)
    if gate:
        if not np.isfinite(W).all():
            raise ValueError(f"{name}: non-finite dequant")
        rms = float(np.sqrt((W ** 2).mean()))
        print(f"  gate {name:<24s} {TYPE_NAME[typ]:>5s} shape {W.shape} "
              f"min {W.min():+.4f} max {W.max():+.4f} rms {rms:.5f}")
        if rms == 0.0:
            raise ValueError(f"{name}: zero rms")
    return W
