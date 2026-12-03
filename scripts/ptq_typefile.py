"""Generate --tensor-type-file maps for the PTQ routes (see docs/ptq-build.md).

Only real matmuls are re-quantized:
  blk.N.attn_{q,k,v,output,gate}.weight   -> route type (ne[0] is 2304/3072, divisible by 256)
  output.weight                           -> IQ3_XXS
  blk.N.loop_{q,k,v,ffn}_ctrl_*.weight    -> F16  (28.3M F32 params, read 3x per token)
  blk.N.ffn_{gate_inp,norm,post_conv,res_query}.weight -> F16
Everything else, experts included, is COPY (bit-identical to the input).

Usage:
    python scripts/ptq_typefile.py <gguf> <B|C|F16> <out.txt>
"""

import re
import struct
import sys

TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 40: "NVFP4",
    42: "Q2_0",
}

ATTN = re.compile(r"^blk\.\d+\.attn_(q|k|v|output|gate)\.weight$")
CTRL = re.compile(r"^blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|forget|gain)\.weight$")
DENSE = re.compile(r"^blk\.\d+\.ffn_(gate_inp|norm|post_conv|res_query)\.weight$")


class R:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def s(self):
        return self.f.read(self.u64()).decode("utf-8", "replace")

    def skip(self, t):
        if t == 8:
            self.s()
        elif t == 9:
            et, n = self.u32(), self.u64()
            for _ in range(n):
                self.skip(et)
        else:
            self.f.read({0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                         10: 8, 11: 8, 12: 8}[t])


def load(path):
    with open(path, "rb") as f:
        r = R(f)
        assert f.read(4) == b"GGUF"
        r.u32()
        nt, nkv = r.u64(), r.u64()
        for _ in range(nkv):
            r.s()
            r.skip(r.u32())
        out = []
        for _ in range(nt):
            name = r.s()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            tt = r.u32()
            r.u64()
            out.append((name, dims, tt))
    return out


def main():
    src, route, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    attn_t = {"B": "IQ3_S", "C": "IQ3_XXS", "F16": None}[route]
    head_t = {"B": "IQ3_XXS", "C": "IQ3_XXS", "F16": None}[route]

    lines = []
    counts = {"attn": 0, "head": 0, "ctrl": 0, "dense": 0, "copy": 0}
    for name, dims, tt in load(src):
        if ATTN.match(name):
            if attn_t is None:
                lines.append(f"{name}=COPY")
                counts["copy"] += 1
            else:
                # a few attn matmuls are F32 in this file; F16 them instead of IQ3
                lines.append(f"{name}={attn_t if TYPES[tt] != 'F32' else 'F16'}")
                counts["attn"] += 1
        elif name == "output.weight":
            lines.append(f"{name}={head_t or 'COPY'}")
            counts["head"] += 1
        elif CTRL.match(name):
            lines.append(f"{name}=F16")
            counts["ctrl"] += 1
        elif DENSE.match(name):
            lines.append(f"{name}=F16")
            counts["dense"] += 1
        else:
            lines.append(f"{name}=COPY")
            counts["copy"] += 1

    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"route {route}: {len(lines)} tensors  {counts}")
    # expected store size from the type map
    print("first attn:", next(l for l in lines if ".attn_q.weight" in l))
    print("first ctrl:", next(l for l in lines if "_ctrl_down" in l))
    print("head:", next(l for l in lines if l.startswith("output.weight")))


if __name__ == "__main__":
    main()
