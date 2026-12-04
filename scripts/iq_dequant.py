"""Dequantizers for the ggml types used by the Inkling-2 expert tensors.

Layouts are taken from build/llama-b12810/ggml/src (the engine the file runs on):
  Q8_0     34 B / 32    d:f16, qs:int8[32]
  Q2_0     18 B / 64    d:f16, qs:u8[16]   2-bit two's-complement-ish (q-1)
  IQ2_XXS  66 B / 256   d:f16, qs:u8[64]
  IQ2_XS   74 B / 256   d:f16, qs:u16[32], scales:u8[8]
  IQ2_S    82 B / 256   d:f16, qs:u8[64], qh:u8[8], scales:u8[8]
  IQ1_S    50 B / 256   d:f16, qs:u8[32], qh:u16[16]
  NVFP4    36 B / 64    d:ue4m3[4], qs:u8[32]

All functions take a bytes-like block buffer and return float32 (rows x elems).
"""
import numpy as np

QK = 256
TYPE_INFO = {
    8:  ("Q8_0", 32, 34),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    22: ("IQ2_S", 256, 82),
    19: ("IQ1_S", 256, 50),
    40: ("NVFP4", 64, 36),
    42: ("Q2_0", 64, 18),
}

# ---------------------------------------------------------------- C tables
_H = 'build/llama-b12810/ggml/src/ggml-common.h'


def _parse_c_table(name):
    """Return the integer literals of a GGML_TABLE_BEGIN(...) initializer."""
    txt = open(_H, 'r', encoding='utf-8', errors='replace').read()
    i = txt.index(f'GGML_TABLE_BEGIN(')
    while True:
        i = txt.index('GGML_TABLE_BEGIN(', i)
        j = txt.index('\n', i)
        head = txt[i:j]
        if f', {name}, ' in head:
            k = txt.index('\n', j + 1)
            body = txt[j + 1:txt.index('GGML_TABLE_END()', k)]
            break
        i = j
    out = []
    for tok in body.replace('\n', ' ').split(','):
        tok = tok.strip()
        if not tok:
            continue
        tok = tok.split('//')[0].strip()
        if not tok:
            continue
        if tok.lower().startswith('0x'):
            out.append(int(tok, 16))
        else:
            out.append(int(tok, 0))
    return out


def _grid_u64(name, n):
    vals = _parse_c_table(name)
    assert len(vals) == n, (name, len(vals), n)
    a = np.array(vals, dtype='<u8')
    return a.view(np.uint8).reshape(n, 8)


def _grid_i8(name, n):
    vals = _parse_c_table(name)
    assert len(vals) == n, (name, len(vals), n)
    a = np.array(vals, dtype='<u8')
    return a.view(np.int8).reshape(n, 8)


GRID_IQ2XXS = _grid_u64('iq2xxs_grid', 256)
GRID_IQ2XS = _grid_u64('iq2xs_grid', 512)
GRID_IQ2S = _grid_u64('iq2s_grid', 1024)
GRID_IQ1S = _grid_i8('iq1s_grid', 2048)
KSIGNS = np.array(_parse_c_table('ksigns_iq2xs'), dtype=np.uint8)
KMASK = np.array(_parse_c_table('kmask_iq2xs'), dtype=np.uint8)
KV_FP4 = np.array(_parse_c_table('kvalues_fp4'), dtype=np.int8)

SIGN_MULT = np.where((KSIGNS[:, None] & KMASK[None, :]) != 0, -1.0, 1.0).astype(np.float32)
# IQ2_S sign bytes are raw 8-bit masks, not an index into ksigns_iq2xs
SIGN_MULT_256 = np.where((np.arange(256, dtype=np.uint16)[:, None] & KMASK[None, :]) != 0,
                         -1.0, 1.0).astype(np.float32)


def row_bytes(tt, k):
    bt, w, b = TYPE_INFO[tt]
    assert k % w == 0
    return k // w * b


def _f16(raw):
    return np.frombuffer(raw, dtype='<f2').astype(np.float32)


def _ue4m3(u):
    u = np.asarray(u, dtype=np.uint8)
    exp = ((u >> 3) & 0xF).astype(np.int32)
    man = (u & 0x7).astype(np.int32)
    raw = np.where(exp == 0,
                   np.ldexp(man.astype(np.float32), -9),
                   np.ldexp(1.0 + man.astype(np.float32) / 8.0, exp - 7))
    # engine returns 0 for 0x00 and 0x7f
    raw = np.where((u == 0) | (u == 0x7F), 0.0, raw)
    return (raw * 0.5).astype(np.float32)


def dequant(raw, tt, nrows, k):
    """raw: bytes of nrows rows of k elements each -> (nrows, k) float32."""
    rb = row_bytes(tt, k)
    nb = k // TYPE_INFO[tt][1]
    if len(raw) != nrows * rb:
        raise ValueError(f'raw len {len(raw)} != {nrows}*{rb}')
    if tt == 8:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nb, 34)
        d = a[:, :, :2].copy().view('<f2').astype(np.float32)[:, :, 0]
        q = a[:, :, 2:].copy().view(np.int8).astype(np.float32)
        return (q * d[:, :, None]).reshape(nrows, k)
    if tt == 42:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nb, 18)
        d = a[:, :, :2].copy().view('<f2').astype(np.float32)[:, :, 0]
        qs = a[:, :, 2:]
        # 00=-1 01=0 10=+1 11=+2 ; 4 per byte, low bits first
        q = np.empty((nrows, nb, 64), dtype=np.float32)
        for j in range(4):
            q[:, :, j::4] = ((qs >> (2 * j)) & 3).astype(np.float32) - 1.0
        return (q * d[:, :, None]).reshape(nrows, k)
    if tt == 40:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nb, 36)
        d = _ue4m3(a[:, :, :4])                 # (r, nb, 4)
        qs = a[:, :, 4:]                        # (r, nb, 32)
        v = np.empty((nrows, nb, 4, 16), dtype=np.float32)
        for s in range(4):
            q = qs[:, :, s * 8:(s + 1) * 8]
            for j in range(8):
                v[:, :, s, j] = KV_FP4[q[:, :, j] & 0xF]
                v[:, :, s, j + 8] = KV_FP4[q[:, :, j] >> 4]
        return (v * d[:, :, :, None]).reshape(nrows, k)
    if tt == 16:  # IQ2_XXS
        a = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nb, 66)
        d = a[:, :, :2].copy().view('<f2').astype(np.float32)[:, :, 0]
        return _deq_iq2xxs(a, d, nrows, nb)
    if tt == 17:  # IQ2_XS
        a = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nb, 74)
        d = a[:, :, :2].copy().view('<f2').astype(np.float32)[:, :, 0]
        qs = a[:, :, 2:66].copy().view('<u2')       # (r,nb,32)
        sc = a[:, :, 66:74]
        out = np.empty((nrows, nb, 256), dtype=np.float32)
        for ib32 in range(8):
            sc_b = sc[:, :, ib32]
            db0 = (d * (0.5 + (sc_b & 0xF)) * 0.25)[:, :, None]
            db1 = (d * (0.5 + (sc_b >> 4)) * 0.25)[:, :, None]
            for l in range(4):
                idx = qs[:, :, 4 * ib32 + l]
                g = GRID_IQ2XS[idx & 511]           # (r,nb,8)
                s = idx >> 9
                sm = SIGN_MULT[s]                   # (r,nb,8)
                db = db0 if l < 2 else db1
                out[:, :, ib32 * 32 + l * 8:ib32 * 32 + l * 8 + 8] = g * sm * db
        return out.reshape(nrows, k)
    if tt == 22:  # IQ2_S
        a = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nb, 82)
        d = a[:, :, :2].copy().view('<f2').astype(np.float32)[:, :, 0]
        qs = a[:, :, 2:66]
        qh = a[:, :, 66:74]
        sc = a[:, :, 74:82]
        out = np.empty((nrows, nb, 256), dtype=np.float32)
        for ib32 in range(8):
            sc_b = sc[:, :, ib32]
            db0 = (d * (0.5 + (sc_b & 0xF)) * 0.25)[:, :, None]
            db1 = (d * (0.5 + (sc_b >> 4)) * 0.25)[:, :, None]
            for l in range(4):
                idx = (qs[:, :, 4 * ib32 + l].astype(np.uint16)
                       | ((qh[:, :, ib32].astype(np.uint16) << (8 - 2 * l)) & 0x300))
                g = GRID_IQ2S[idx]                  # (r,nb,8)
                # signs bytes: qs[32..63] + 4*ib32 + l
                sb = qs[:, :, 32 + 4 * ib32 + l]
                sm = SIGN_MULT_256[sb]
                db = db0 if l < 2 else db1
                out[:, :, ib32 * 32 + l * 8:ib32 * 32 + l * 8 + 8] = g * sm * db
        return out.reshape(nrows, k)
    if tt == 19:  # IQ1_S
        a = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nb, 50)
        d = a[:, :, :2].copy().view('<f2').astype(np.float32)[:, :, 0]
        qs = a[:, :, 2:34]
        qh = a[:, :, 34:50].copy().view('<u2')     # (r,nb,8)
        out = np.empty((nrows, nb, 256), dtype=np.float32)
        for ib in range(8):
            qhb = qh[:, :, ib]
            dl = (d * (2 * ((qhb >> 12) & 7) + 1))[:, :, None]
            delta = np.where((qhb & 0x8000) != 0, -0.125, 0.125).astype(np.float32)[:, :, None]
            for l in range(4):
                idx = (qs[:, :, 4 * ib + l].astype(np.uint16)
                       | (((qhb >> (3 * l)) & 7) << 8))
                g = GRID_IQ1S[idx]                  # (r,nb,8)
                out[:, :, ib * 32 + l * 8:ib * 32 + l * 8 + 8] = dl * (g + delta)
        return out.reshape(nrows, k)
    raise ValueError(f'type {tt} not implemented')


def _deq_iq2xxs(a, d, nrows, nb):
    qs = a[:, :, 2:]                                  # 64 bytes
    out = np.empty((nrows, nb, 256), dtype=np.float32)
    # engine reads aux32 = qs[4*ib32 .. 4*ib32+8) (8 bytes) for ib32=0..7,
    # i.e. 4-byte stride with 8-byte window; the last group reads past qs
    # into ... nothing. Re-check: QK_K/32 = 8 groups, 8 bytes each = 64 bytes
    # exactly, so the stride is actually 8, not 4.  (4*ib32 is the u16 index.)
    for ib32 in range(8):
        blk = np.ascontiguousarray(qs[:, :, 8 * ib32:8 * ib32 + 8])
        aux = blk.reshape(nrows, nb, 2, 4).copy().view('<u4')[:, :, :, 0]
        aux0 = aux[..., 0]
        aux1 = aux[..., 1]
        db = (d * (0.5 + (aux1 >> 28)) * 0.25)[:, :, None]
        for l in range(4):
            g = GRID_IQ2XXS[(aux0 >> (8 * l)) & 0xFF]   # aux8[l]
            s = (aux1 >> (7 * l)) & 127
            sm = SIGN_MULT[s]
            out[:, :, ib32 * 32 + l * 8:ib32 * 32 + l * 8 + 8] = g * sm * db
    return out.reshape(nrows, 256 * nb)
