"""Minimal GGUF v3 reader/writer for tensor-level splicing + F32->F16 casting.

Why: llama-quantize in this build cannot COPY individual tensors (base COPY ignores all
overrides; there is no per-tensor copy token) and refuses F32->F16. So the route files are
built as:
  1. extract  : subset GGUF of the 120 attention matmuls + output.weight
  2. quantize : llama-quantize that ~0.8 GB subset (fast, low RAM), with
                --output-tensor-type IQ3_XXS for the head
  3. splice   : full 744-tensor model = donor attention/head + F32->F16 control cast +
                original bytes for everything else (experts stay bit-identical)

Usage:
  python scripts/gguf_splice.py extract --src in.gguf --names names.txt --out sub.gguf
  python scripts/gguf_splice.py splice  --orig in.gguf --donor sub-q.gguf --out final.gguf --f16-control
  python scripts/gguf_splice.py info    --src in.gguf
"""

import argparse
import os
import re
import struct
import sys

# ggml type id -> (name, weights per block, bytes per block)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 40: ("NVFP4", 64, 36), 42: ("Q2_0", 64, 18),
}
TYPE_ID = {v[0]: k for k, v in TYPES.items()}
F32, F16 = 0, 1

U8, I8, U16, I16, U32, I32, F32T, BOOL, STR, ARR, U64, I64, F64 = range(13)
_SCALAR = {U8: ("<B", 1), I8: ("<b", 1), U16: ("<H", 2), I16: ("<h", 2),
           U32: ("<I", 4), I32: ("<i", 4), F32T: ("<f", 4), BOOL: ("<?", 1),
           U64: ("<Q", 8), I64: ("<q", 8), F64: ("<d", 8)}

CTRL = re.compile(r"^blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|forget|gain)\.weight$")
DENSE = re.compile(r"^blk\.\d+\.ffn_(gate_inp|norm|post_conv|res_query)\.weight$")


class Reader:
    def __init__(self, f):
        self.f = f

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"wanted {n} bytes, got {len(b)}")
        return b

    def u32(self):
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.raw(8))[0]

    def string(self):
        return self.raw(self.u64()).decode("utf-8", "replace")

    def value(self, t):
        if t in _SCALAR:
            fmt, n = _SCALAR[t]
            return struct.unpack(fmt, self.raw(n))[0]
        if t == STR:
            return self.string()
        raise ValueError(f"bad KV type {t}")


class Writer:
    def __init__(self, f):
        self.f = f

    def raw(self, b):
        self.f.write(b)

    def u32(self, v):
        self.f.write(struct.pack("<I", v))

    def u64(self, v):
        self.f.write(struct.pack("<Q", v))

    def string(self, s):
        b = s.encode("utf-8")
        self.u64(len(b))
        self.raw(b)

    def scalar(self, t, v):
        fmt, _ = _SCALAR[t]
        self.raw(struct.pack(fmt, v))


def tensor_nbytes(n, tt):
    if tt not in TYPES:
        raise ValueError(f"unhandled ggml type {tt}")
    _, w, b = TYPES[tt]
    if n % w:
        raise ValueError(f"type {tt}: {n} elements not a multiple of {w}")
    return n // w * b


def read_gguf(path):
    with open(path, "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        kvs = []
        for _ in range(n_kv):
            key = r.string()
            t = r.u32()
            if t == ARR:
                et = r.u32()
                n = r.u64()
                kvs.append((key, t, et, [r.value(et) for _ in range(n)]))
            else:
                kvs.append((key, t, None, r.value(t)))
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            tt = r.u32()
            off = r.u64()
            infos.append({"name": name, "dims": dims, "type": tt, "off": off})
        end = f.tell()
    alignment = 32
    for key, t, _, val in kvs:
        if key == "general.alignment" and t == U32:
            alignment = val
    return {"version": version, "kvs": kvs, "infos": infos, "alignment": alignment,
            "data_offset": (end + alignment - 1) // alignment * alignment}


def np_f32_to_f16(buf):
    try:
        import numpy as np
        return np.frombuffer(buf, dtype="<f4").astype("<f2").tobytes()
    except ImportError:
        n = len(buf) // 4
        out = bytearray(n * 2)
        struct.pack_into(f"<{n}e", out, 0, *struct.unpack(f"<{n}f", buf))
        return bytes(out)


def write_gguf(path, kvs, infos, alignment, chunk=8 << 20):
    """infos: list of dicts {name, dims, type, size, src, src_off, conv}."""
    off = 0
    for e in infos:
        e["new_off"] = off
        off = (off + e["size"] + alignment - 1) // alignment * alignment

    with open(path, "wb", buffering=1 << 20) as f:
        w = Writer(f)
        w.raw(b"GGUF")
        w.u32(3)
        w.u64(len(infos))
        w.u64(len(kvs))
        for key, t, et, val in kvs:
            w.string(key)
            w.u32(t)
            if t == ARR:
                w.u32(et)
                w.u64(len(val))
                for v in val:
                    if et == STR:
                        w.string(v)
                    else:
                        w.scalar(et, v)
            elif t == STR:
                w.string(val)
            else:
                w.scalar(t, val)
        for e in infos:
            w.string(e["name"])
            w.u32(len(e["dims"]))
            for d in e["dims"]:
                w.u64(d)
            w.u32(e["type"])
            w.u64(e["new_off"])
        pos = f.tell()
        f.write(b"\0" * ((alignment - pos % alignment) % alignment))

        opened = {}
        try:
            for e in infos:
                if e["src"] not in opened:
                    opened[e["src"]] = open(e["src"], "rb")
                g = opened[e["src"]]
                g.seek(e["src_off"])
                if e["conv"] == "f32->f16":
                    buf = g.read(e["src_size"])
                    if len(buf) != e["src_size"]:
                        raise EOFError(f"{e['src']}: short read for {e['name']}")
                    f.write(np_f32_to_f16(buf))
                else:
                    left = e["size"]
                    while left:
                        b = g.read(min(chunk, left))
                        if not b:
                            raise EOFError(f"{e['src']}: short read at {e['src_off']}")
                        f.write(b)
                        left -= len(b)
                f.write(b"\0" * ((alignment - e["size"] % alignment) % alignment))
        finally:
            for g in opened.values():
                g.close()


def by_name(info):
    return {e["name"]: e for e in info["infos"]}


def cmd_extract(args):
    info = read_gguf(args.src)
    src = by_name(info)
    want = [l.strip() for l in open(args.names, encoding="utf-8") if l.strip()]
    missing = [n for n in want if n not in src]
    if missing:
        raise SystemExit(f"{len(missing)} names missing: {missing[:5]}")
    infos = []
    for n in want:
        e = src[n]
        cnt = 1
        for d in e["dims"]:
            cnt *= d
        size = tensor_nbytes(cnt, e["type"])
        infos.append({"name": n, "dims": e["dims"], "type": e["type"], "size": size,
                      "src": args.src, "src_off": info["data_offset"] + e["off"],
                      "src_size": size, "conv": None})
    write_gguf(args.out, info["kvs"], infos, info["alignment"])
    print(f"extract: {len(infos)} tensors -> {args.out} "
          f"({os.path.getsize(args.out)/1e9:.3f} GB)")


def cmd_splice(args):
    base = read_gguf(args.orig)
    donor = read_gguf(args.donor) if args.donor else None
    don = by_name(donor) if donor else {}
    infos = []
    n_don = n_conv = n_copy = 0
    for e in base["infos"]:
        n = e["name"]
        cnt = 1
        for d in e["dims"]:
            cnt *= d
        size = tensor_nbytes(cnt, e["type"])
        if n in don:
            d = don[n]
            dcnt = 1
            for x in d["dims"]:
                dcnt *= x
            dsize = tensor_nbytes(dcnt, d["type"])
            infos.append({"name": n, "dims": d["dims"], "type": d["type"], "size": dsize,
                          "src": args.donor, "src_off": donor["data_offset"] + d["off"],
                          "src_size": dsize, "conv": None})
            n_don += 1
        elif args.f16_set != "none" and e["type"] == F32 and (
                (args.f16_set in ("ctrl", "both") and CTRL.match(n)) or
                (args.f16_set in ("dense", "both") and DENSE.match(n))):
            infos.append({"name": n, "dims": e["dims"], "type": F16, "size": size // 2,
                          "src": args.orig, "src_off": base["data_offset"] + e["off"],
                          "src_size": size, "conv": "f32->f16"})
            n_conv += 1
        else:
            infos.append({"name": n, "dims": e["dims"], "type": e["type"], "size": size,
                          "src": args.orig, "src_off": base["data_offset"] + e["off"],
                          "src_size": size, "conv": None})
            n_copy += 1
    write_gguf(args.out, base["kvs"], infos, base["alignment"])
    print(f"splice: donor={n_don} f16={n_conv} copy={n_copy} -> {args.out} "
          f"({os.path.getsize(args.out)/1e9:.3f} GB, {os.path.getsize(args.out)/2**30:.3f} GiB)")


def cmd_info(args):
    info = read_gguf(args.src)
    total = 0
    per = {}
    for e in info["infos"]:
        cnt = 1
        for d in e["dims"]:
            cnt *= d
        b = tensor_nbytes(cnt, e["type"])
        total += b
        name = TYPES.get(e["type"], ("?",))[0]
        per[name] = per.get(name, 0) + b
    print(f"{args.src}: v{info['version']} tensors={len(info['infos'])} "
          f"kvs={len(info['kvs'])} align={info['alignment']} "
          f"data_off={info['data_offset']} payload={total/1e9:.3f} GB "
          f"({total/2**30:.3f} GiB) bpw={8*total/sum(_params(e) for e in info['infos']):.4f}")
    for k, v in sorted(per.items(), key=lambda kv: -kv[1]):
        print(f"  {k:9s} {v/1e9:7.3f} GB")


def _params(e):
    p = 1
    for d in e["dims"]:
        p *= d
    return p


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--src", required=True)
    e.add_argument("--names", required=True)
    e.add_argument("--out", required=True)
    s = sub.add_parser("splice")
    s.add_argument("--orig", required=True)
    s.add_argument("--donor", default=None)
    s.add_argument("--out", required=True)
    s.add_argument("--f16-set", choices=["none", "ctrl", "dense", "both"], default="none")
    i = sub.add_parser("info")
    i.add_argument("--src", required=True)
    args = ap.parse_args()
    {"extract": cmd_extract, "splice": cmd_splice, "info": cmd_info}[args.cmd](args)


if __name__ == "__main__":
    main()
