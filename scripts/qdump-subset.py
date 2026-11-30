"""Write a QDMP1 subset: selected token indices, one layer slot.

Used to compare the query covariance of generated positions, question-prefill
positions and document positions without touching the GPU.

Usage: python scripts/qdump-subset.py <src.bin> <layer> <out.bin> <tokens|every:N>
"""
import struct
import sys

src, layer, dst, sel = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
b = open(src, "rb").read()
assert b[:8] == b"QDMP1\0\0\0", src
n_slots, nh, hd, n_tok = struct.unpack_from("<4I", b, 8)
layers = list(struct.unpack_from(f"<{n_slots}I", b, 24))
slot = next(i for i, l in enumerate(layers) if l == layer)
off = 24 + 4 * n_slots
rec = n_slots * nh * hd
if sel.startswith("every:"):
    step = int(sel.split(":")[1])
    toks = list(range(0, n_tok, step))
else:
    toks = [int(x) for x in sel.split(",") if x.strip()]
head = b"QDMP1\0\0\0" + struct.pack("<4I", 1, nh, hd, len(toks)) + struct.pack("<I", layer)
with open(dst, "wb") as f:
    f.write(head)
    for t in toks:
        base = (t * rec + slot * nh * hd) * 4
        f.write(b[off + base: off + base + nh * hd * 4])
print(f"{dst}: {len(toks)} tokens of layer {layer} from {src}")
