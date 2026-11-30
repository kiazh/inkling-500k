"""Wrap an existing [token][24][128] f32 q.bin as a QDMP1 dump.

The analyzer's Sigma_q was fitted on the 128 queries of the 128K dump, and the
engine audit's single query is token 0 of that same file. This rebuilds that
metric through the engine's own fit path, so the A/B separates "the metric is
fitted on the query's own regime" from "the metric comes from a 500K decode".

Usage: python scripts/mk-qdump.py <q.bin> <out.bin> <layer> [n_slots]
"""
import struct
import sys

src, dst, layer = sys.argv[1], sys.argv[2], int(sys.argv[3])
n_slots = int(sys.argv[4]) if len(sys.argv) > 4 else 1

raw = open(src, "rb").read()
assert len(raw) % (24 * 128 * 4) == 0, f"q.bin is not a multiple of 24x128 f32: {len(raw)}"
n_tok = len(raw) // (24 * 128 * 4)
head = b"QDMP1\0\0\0" + struct.pack("<4I", n_slots, 24, 128, n_tok) + struct.pack(f"<{n_slots}I", *([layer] * n_slots))
row = 24 * 128 * 4
with open(dst, "wb") as f:
    f.write(head)
    # [t][s][h][d]: per token, the same query set in every slot. A layer pools
    # all of its slots, so repeating the set leaves Sigma_q unchanged.
    for t in range(n_tok):
        blk = raw[t * row:(t + 1) * row]
        for _ in range(n_slots):
            f.write(blk)
print(f"{dst}: {n_tok} tokens x {n_slots} slots (layer {layer}), {len(head) + len(raw) * n_slots} B")
