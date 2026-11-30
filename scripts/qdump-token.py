"""Extract one token's dqc row from a QDMP1 dump as a q.bin the audit can load.

The audit (`--bench-sel`) reads <dir>/q.bin as [token][24][128] f32 and scores
token SEL_TOK against the 500K cache. This pulls a real query out of a 500K
decode dump, so the audit's query regime can be matched to the metric's.

Usage: python scripts/qdump-token.py <dump.bin> <layer> <token> <out/q.bin>
"""
import struct
import sys

src, layer, tok, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
b = open(src, "rb").read()
n_slots, nh, hd, n_tok = struct.unpack_from("<4I", b, 8)
layers = list(struct.unpack_from(f"<{n_slots}I", b, 24))
slot = next(i for i, l in enumerate(layers) if l == layer)
off = 24 + 4 * n_slots + ((tok * n_slots + slot) * nh * hd) * 4
row = b[off:off + nh * hd * 4]
assert len(row) == nh * hd * 4
open(dst, "wb").write(row)
vals = struct.unpack(f"<{nh * hd}f", row)
print(f"{dst}: layer {layer} slot {slot} token {tok}/{n_tok}, rms {(sum(v * v for v in vals) / len(vals)) ** 0.5:.4f}")
