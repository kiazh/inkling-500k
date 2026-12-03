"""CPU check of the IQ3_XXS packed layout + rows14 row mapping.

The rows14 GEMV reads the same repacked 100 B block as the shipped one-row
kernel; this checks that packed decode against a literal transcription of
llama.cpp dequantize_row_iq3_xxs on real route-C rows, and that the host row
mapping (2 * (64 / n_blocks) rows per workgroup) covers every row exactly once.

CPU only; no Vulkan.
"""
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gguf_splice as gs  # noqa: E402

MODEL = Path(r"C:\Users\kiash\inkling-500k\models\inkling-ptqC.gguf")


def rust_table(name):
    txt = (ROOT / "rust-engine" / "src" / "bin" / "iq3_table.rs").read_text()
    m = re.search(rf"pub const {name}: \[u32; \d+\] = \[(.*?)\];", txt, re.S)
    return [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]


def ksigns():
    txt = (ROOT / "rust-engine" / "src" / "bin" / "iq2_tables.rs").read_text()
    m = re.search(r"pub const KSIGNS_IQ2XS: \[u8; 128\] = \[(.*?)\];", txt, re.S)
    return [int(x) for x in re.findall(r"\d+", m.group(1))]


def f16(b, o):
    return struct.unpack("<e", b[o:o + 2])[0]


def grid_bytes(i):
    return [(GRID[i] >> (8 * j)) & 0xFF for j in range(4)]


def ref_row(raw, k):
    """llama.cpp dequantize_row_iq3_xxs, k/256 blocks."""
    out = []
    for blk in range(k // 256):
        b = raw[blk * 98:(blk + 1) * 98]
        d = f16(b, 0)
        qs = b[2:66]
        ss = b[66:98]
        for ib in range(8):
            aux = int.from_bytes(ss[4 * ib:4 * ib + 4], "little")
            db = d * (0.5 + (aux >> 28)) * 0.5
            for l in range(4):
                signs = SIGNS[(aux >> (7 * l)) & 127]
                g1 = grid_bytes(qs[8 * ib + 2 * l])
                g2 = grid_bytes(qs[8 * ib + 2 * l + 1])
                for j in range(4):
                    out.append(db * g1[j] * (-1.0 if signs & (1 << j) else 1.0))
                for j in range(4):
                    out.append(db * g2[j] * (-1.0 if signs & (1 << (j + 4)) else 1.0))
    return out


def pack_row(raw):
    out = bytearray(len(raw) // 98 * 100)
    for b in range(len(raw) // 98):
        s = raw[b * 98:(b + 1) * 98]
        o = b * 100
        out[o:o + 2] = s[0:2]
        out[o + 4:o + 68] = s[2:66]
        out[o + 68:o + 100] = s[66:98]
    return bytes(out)


def rows14_row(packed, k):
    """The new shader's per-thread block decode, indexed exactly as in GLSL."""
    out = []
    nb = k // 256
    for b in range(nb):
        blk = packed[b * 100:(b + 1) * 100]
        d = f16(blk, 0)
        for ib in range(8):
            aux = int.from_bytes(blk[68 + 4 * ib:72 + 4 * ib], "little")
            db = d * (0.5 + (aux >> 28)) * 0.5
            for l in range(4):
                signs = SIGNS[(aux >> (7 * l)) & 127]
                qs = 4 + ib * 8 + 2 * l
                g1 = grid_bytes(blk[qs])
                g2 = grid_bytes(blk[qs + 1])
                for j in range(4):
                    out.append(db * g1[j] * (-1.0 if signs & (1 << j) else 1.0))
                for j in range(4):
                    out.append(db * g2[j] * (-1.0 if signs & (1 << (j + 4)) else 1.0))
    return out


def check_rows():
    tensors = ["blk.0.attn_v.weight", "blk.6.attn_gate.weight", "output.weight"]
    d = gs.read_gguf(MODEL)
    for name in tensors:
        info = next(t for t in d["infos"] if t["name"] == name)
        assert info["type"] == 18, (name, info["type"])
        k, nrows = info["dims"]
        rb = k // 256 * 98
        off = d["data_offset"] + info["off"]
        x = [((i * 37) % 101 - 50) / 50.0 for i in range(k)]
        with open(MODEL, "rb") as f:
            for row in (0, 3, nrows // 2, nrows - 1):
                f.seek(off + row * rb)
                raw = f.read(rb)
                ref = ref_row(raw, k)
                got = rows14_row(pack_row(raw), k)
                assert len(ref) == k == len(got), (len(ref), k, len(got))
                max_abs = max(abs(a - b) for a, b in zip(ref, got))
                rd = sum(a * b for a, b in zip(ref, x))
                gd = sum(a * b for a, b in zip(got, x))
                print(f"{name:24} row {row:6}  max_abs {max_abs:.3e}  "
                      f"dot {rd:.6f} vs {gd:.6f}")
                assert max_abs == 0.0, max_abs


def check_mapping():
    for k, want in ((2304, 14), (3072, 10)):
        nb = k // 256
        rpw = 2 * (64 // nb)
        assert rpw == want, (k, rpw)
        for n_rows in (1024, 2304, 3072, 201024):
            covered = []
            wgs = (n_rows + rpw - 1) // rpw
            for wg in range(wgs):
                tid = 0
                while tid < 64:
                    pair = tid // nb
                    if pair * 2 >= rpw:
                        break
                    row0 = wg * rpw + pair * 2
                    if row0 < n_rows:
                        covered.append(row0)
                    if row0 + 1 < n_rows:
                        covered.append(row0 + 1)
                    tid += nb
            assert sorted(covered) == list(range(n_rows)), (k, n_rows, len(covered))
        print(f"rows14 mapping K={k}: {rpw} rows/WG, all rows exactly once "
              f"(1024/2304/3072/201024)")


def main():
    global GRID, SIGNS
    GRID = rust_table("IQ3XXS_GRID")
    SIGNS = ksigns()
    assert len(GRID) == 256 and len(SIGNS) == 128
    check_mapping()
    check_rows()


if __name__ == "__main__":
    main()
