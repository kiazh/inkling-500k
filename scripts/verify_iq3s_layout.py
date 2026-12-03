"""CPU check of the IQ3_S packed layout used by iq3s_rows14 / prefill_gemm_iq3s.

Two independent decoders on the same real GGUF row:
  ref  : a literal transcription of llama.cpp dequantize_row_iq3_s
         (qh[0]/qh[1] shift form, signs advanced per 64-value chunk)
  ours : the packed 112-byte layout the engine builds ([d:4][qs:64][qh:8]
         [signs:32][scales:4]) indexed the way the shader indexes it
         (high bit of qs[8*ib+m] = qh bit m, signs[4*ib + (m>>1)] nibble).

Compares elementwise floats and a 2304-dot. CPU only; no Vulkan.
"""
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gguf_splice as gs  # noqa: E402

MODEL = Path(r"C:\Users\kiash\inkling-500k\models\inkling-ptqC.gguf")
TENSOR = "blk.0.attn_output.weight"


def load_grid():
    txt = (ROOT / "rust-engine" / "src" / "bin" / "iq3s_table.rs").read_text()
    vals = [int(x, 16) for x in __import__("re").findall(r"0x[0-9a-fA-F]{8}", txt)]
    assert len(vals) == 512, len(vals)
    return vals


def grid_bytes(grid, i):
    return [(grid[i] >> (8 * j)) & 0xFF for j in range(4)]


def f16(b, o):
    return struct.unpack("<e", b[o:o + 2])[0]


def ref_row(row, k):
    """llama.cpp dequantize_row_iq3_s over k/256 blocks."""
    out = []
    for b in range(k // 256):
        out.extend(ref_block(row[b * 110:(b + 1) * 110]))
    return out


def ref_block(blk):
    """llama.cpp dequantize_row_iq3_s, one 256-value block."""
    d = f16(blk, 0)
    qs = blk[2:66]
    qh = blk[66:74]
    signs = blk[74:106]
    scales = blk[106:110]
    y = []
    qi = 0
    si = 0
    hi = 0
    for _chunk in range(4):
        db1 = d * (1 + 2 * (scales[_chunk] & 0xF))
        db2 = d * (1 + 2 * (scales[_chunk] >> 4))
        for half, db, qhb in ((0, db1, qh[hi]), (1, db2, qh[hi + 1])):
            qb = qi + 8 * half
            sb = si + 4 * half
            for l in range(4):
                g1 = grid_bytes(grid, qs[qb + 2 * l] | ((qhb << (8 - 2 * l)) & 256))
                g2 = grid_bytes(grid, qs[qb + 2 * l + 1] | ((qhb << (7 - 2 * l)) & 256))
                s = signs[sb + l]
                for j in range(4):
                    y.append(db * g1[j] * (-1.0 if s & (1 << j) else 1.0))
                for j in range(4):
                    y.append(db * g2[j] * (-1.0 if s & (1 << (j + 4)) else 1.0))
        qi += 16
        si += 8
        hi += 2
    return y


def pack_row(raw):
    """repack_iq3s: 110 B -> 112 B words [d:4][qs:64][qh:8][signs:32][scales:4]."""
    out = bytearray(len(raw) // 110 * 112)
    for b in range(len(raw) // 110):
        s = raw[b * 110:(b + 1) * 110]
        o = b * 112
        out[o:o + 2] = s[0:2]
        out[o + 4:o + 68] = s[2:66]
        out[o + 68:o + 76] = s[66:74]
        out[o + 76:o + 108] = s[74:106]
        out[o + 108:o + 112] = s[106:110]
    return bytes(out)


def ours_row(packed, k):
    out = []
    for b in range(k // 256):
        out.extend(ours_block(packed[b * 112:(b + 1) * 112]))
    return out


def ours_block(packed):
    d = f16(packed, 0)
    qs = packed[4:68]
    qh = packed[68:76]
    signs = packed[76:108]
    scales = packed[108:112]
    y = []
    for ib in range(8):
        sc = (scales[ib // 2] >> (4 * (ib % 2))) & 0xF
        db = d * (1 + 2 * sc)
        for l in range(4):
            for m in (2 * l, 2 * l + 1):
                idx = qs[8 * ib + m] | (((qh[ib] >> m) & 1) << 8)
                g = grid_bytes(grid, idx)
                s = signs[4 * ib + (m >> 1)]
                bit = 0 if m % 2 == 0 else 4
                for j in range(4):
                    y.append(db * g[j] * (-1.0 if s & (1 << (bit + j)) else 1.0))
    return y


def main():
    global grid
    grid = load_grid()
    d = gs.read_gguf(MODEL)
    info = next(t for t in d["infos"] if t["name"] == TENSOR)
    assert info["type"] == 21, info
    k, nrows = info["dims"]
    row_bytes = k // 256 * 110
    off = d["data_offset"] + info["off"]
    x = [((i * 37) % 101 - 50) / 50.0 for i in range(k)]
    ncheck = 4
    with open(MODEL, "rb") as f:
        for row in (0, 7, 1000, nrows - 1):
            f.seek(off + row * row_bytes)
            raw = f.read(row_bytes)
            ref = ref_row(raw, k)
            pack = pack_row(raw)
            assert len(pack) == row_bytes // 110 * 112, len(pack)
            got = ours_row(pack, k)
            assert len(ref) == k == len(got)
            max_abs = max(abs(a - b) for a, b in zip(ref, got))
            ref_dot = sum(a * b for a, b in zip(ref, x))
            got_dot = sum(a * b for a, b in zip(got, x))
            print(f"row {row:6}  max_abs {max_abs:.3e}  ref_dot {ref_dot:.6f}  ours {got_dot:.6f}  "
                  f"reldiff {abs(ref_dot - got_dot) / max(abs(ref_dot), 1e-9):.2e}")
            ncheck -= 1
            if ncheck == 0:
                break


if __name__ == "__main__":
    main()
