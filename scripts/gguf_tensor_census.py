"""CPU-only GGUF tensor census: name, type, shape, bytes. No GPU, no model load.

Used by docs/reference-engine.md to put our per-tensor weight bytes next to the
published oQ4e model card (16,211,691,939 B total, 4.915 bits/weight).
"""
from __future__ import annotations
import struct, sys, collections, json, os

GGML_TYPE_SIZE = {  # bytes per block
    0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32),
    6: (22, 32), 7: (24, 32), 8: (34, 32), 9: (36, 32),
    10: (84, 256), 11: (110, 256), 12: (144, 256), 13: (176, 256),
    14: (210, 256), 15: (292, 256), 16: (66, 256), 17: (74, 256),
    18: (98, 256), 19: (50, 256), 20: (18, 32), 21: (110, 256),
    22: (82, 256), 23: (136, 256), 24: (36, 32), 25: (44, 32),
    26: (40, 32), 27: (2, 1), 28: (2, 1), 29: (2, 1), 30: (2, 1),
}
TNAME = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1",
         8: "q8_0", 9: "q8_1", 10: "q2_k", 11: "q3_k", 12: "q4_k", 13: "q5_k",
         14: "q6_k", 15: "q8_k", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs",
         19: "iq1_s", 20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs",
         24: "i8", 25: "i16", 26: "i32", 27: "i64", 28: "f64", 29: "iq1_m",
         30: "bf16"}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def main(path):
    with open(path, "rb") as f:
        magic, ver = struct.unpack("<II", f.read(8))
        assert magic == 0x46554747, hex(magic)
        nt, nkv = struct.unpack("<QQ", f.read(16))
        SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                  10: 8, 11: 8, 12: 8}
        for _ in range(nkv):
            read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if t == 8:
                read_str(f)
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                if et == 8:
                    for _ in range(n):
                        read_str(f)
                elif et == 9:
                    raise ValueError("nested array")
                else:
                    f.read(SCALAR[et] * n)
            else:
                f.read(SCALAR[t])
        tensors = []
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            tt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            nel = 1
            for d in dims:
                nel *= d
            tensors.append(dict(name=name, type=TNAME.get(tt, f"t{tt}"), n=nel,
                                bytes=0, off=off,
                                shape=[int(d) for d in dims]))
        data_start = f.tell()
    # size from next offset where possible
    tensors.sort(key=lambda x: x["off"])
    fsz = os.path.getsize(path)
    for i, t in enumerate(tensors):
        nxt = tensors[i + 1]["off"] if i + 1 < len(tensors) else fsz - data_start
        t["bytes"] = nxt - t["off"]
    by_type = collections.Counter()
    by_class = collections.Counter()
    for t in tensors:
        by_type[t["type"]] += t["bytes"]
        nm = t["name"]
        cls = ("expert" if "experts" in nm or "ffn" in nm else
               "attn" if any(k in nm for k in ("attn", "wq", "wk", "wv", "wo")) else
               "head" if ("token_embd" in nm or "output" in nm or "lm_head" in nm) else
               "router" if "router" in nm or "gate" in nm else "other")
        by_class[cls] += t["bytes"]
    out = dict(path=path, file_bytes=fsz, data_start=data_start,
               counts=dict(by_type), classes=dict(by_class),
               tensors={t["name"]: [t["type"], t["shape"], t["bytes"]] for t in tensors})
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1])
