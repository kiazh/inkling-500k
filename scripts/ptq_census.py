"""Tensor-type census and bytes/token model for the Inkling 2 Mini GGUF.

CPU only. Reads the GGUF header (no tensor payload), so it runs in seconds and cannot
disturb a GPU job. Produces the table behind docs/ptq-2026.md.

Usage:
    python scripts/ptq_census.py models/Inkling-2-Mini-UD-IQ2_XXS.gguf [--json out.json]

The visit model is the shipped one: loop.start=6, loop.end=18, loop.count=3, so layers
6-17 are read 3x per token and all other layers 1x. Experts are read 8 of 128 per visit.
`output.weight` is read once; `token_embd.weight` is not read at decode.
"""

import argparse
import collections
import json
import struct

# ggml type id -> (name, weights per block, bytes per block). Types 40/42 are the 2026
# additions present in this file; 40=NVFP4, 42=Q2_0 (see rust-engine/src/gguf.rs:257-258).
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    40: ("NVFP4", 64, 36), 42: ("Q2_0", 64, 18),
}


class Reader:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def string(self):
        return self.f.read(self.u64()).decode("utf-8", "replace")

    def skip(self, t):
        if t == 8:
            self.string()
        elif t == 9:
            et, n = self.u32(), self.u64()
            for _ in range(n):
                self.skip(et)
        else:
            size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}.get(t)
            if size is None:
                raise ValueError(f"unknown metadata type {t}")
            self.f.read(size)


def load(path):
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        version, n_tensors, n_kv = r.u32(), r.u64(), r.u64()
        hparams = {}
        for _ in range(n_kv):
            key = r.string()
            t = r.u32()
            if t in (4, 5, 6):
                raw = f.read(4)
                hparams[key] = struct.unpack("<i" if t == 4 else "<f" if t == 6 else "<I", raw)[0]
            elif t == 8:
                hparams[key] = r.string()
            else:
                r.skip(t)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            tt = r.u32()
            r.u64()  # offset
            tensors.append((name, dims, tt))
    return version, hparams, tensors


def n_elements(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def nbytes(n, tt):
    if tt not in TYPES:
        raise ValueError(f"unhandled ggml type {tt}")
    _, w, b = TYPES[tt]
    if n % w:
        raise ValueError(f"type {tt}: {n} elements is not a whole number of {w}-blocks")
    return n // w * b


def layer_of(name):
    if name.startswith("blk."):
        return int(name.split(".")[1])
    return None


def visits(name):
    l = layer_of(name)
    return 3 if (l is not None and 6 <= l <= 17) else 1


def category(name):
    if "exps" in name:
        return "experts"
    if name in ("output.weight", "token_embd.weight"):
        return "head"
    if "attn" in name:
        return "attn"
    if "loop" in name or "control" in name:
        return "loop"
    if "ffn" in name:
        return "ffn"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--json")
    ap.add_argument("--bw", type=float, default=140.0, help="measured GB/s plateau")
    args = ap.parse_args()

    version, hp, tensors = load(args.gguf)
    store = collections.defaultdict(float)
    per_token = collections.defaultdict(float)
    params = collections.defaultdict(int)
    active_params = collections.defaultdict(int)
    by_type = collections.defaultdict(lambda: [0, 0.0])
    attn_type = collections.defaultdict(float)

    for name, dims, tt in tensors:
        n = n_elements(dims)
        b = nbytes(n, tt)
        cat = category(name)
        v = visits(name)
        store[cat] += b
        params[cat] += n
        by_type[TYPES[tt][0]][0] += n
        by_type[TYPES[tt][0]][1] += b
        if cat == "experts":
            per_token[cat] += b * (8 / 128) * v
            active_params[cat] += n * (8 / 128) * v
        elif cat == "head":
            if name == "output.weight":
                per_token[cat] += b
                active_params[cat] += n
        else:
            per_token[cat] += b * v
            active_params[cat] += n * v
        if cat == "attn":
            attn_type[TYPES[tt][0]] += b

    order = ["attn", "loop", "ffn", "experts", "head", "other"]
    total_store = sum(store.values())
    total_tok = sum(per_token.values())
    total_params = sum(params.values())
    total_active = sum(active_params.values())

    lines = []
    lines.append(f"file: {args.gguf}")
    lines.append(f"gguf version {version}, {len(tensors)} tensors, "
                 f"{total_params/1e9:.2f}B params, {total_store/1e9:.3f} GB, "
                 f"{8*total_store/total_params:.2f} bpw")
    lines.append(f"token-active params: {total_active/1e9:.3f}B "
                 f"({8*total_tok/total_active:.2f} bpw over the active set)")
    lines.append("")
    lines.append(f"{'term':10s} {'params B':>9s} {'store GB':>9s} {'bpw':>6s} {'GB/token':>9s} {'share':>7s}")
    for cat in order:
        if not store[cat]:
            continue
        lines.append(f"{cat:10s} {params[cat]/1e9:9.2f} {store[cat]/1e9:9.3f} "
                     f"{8*store[cat]/params[cat]:6.2f} {per_token[cat]/1e9:9.3f} "
                     f"{100*per_token[cat]/total_tok:6.1f}%")
    lines.append(f"{'TOTAL':10s} {total_params/1e9:9.2f} {total_store/1e9:9.3f} "
                 f"{8*total_store/total_params:6.2f} {total_tok/1e9:9.3f}  100.0%")
    lines.append("")
    lines.append(f"bytes/token = {total_tok/1e9:.3f} GB -> {total_tok/1e9/args.bw*1000:.2f} ms "
                 f"-> {args.bw/(total_tok/1e9):.1f} tok/s at {args.bw:.0f} GB/s, zero KV/overhead")
    lines.append("")
    lines.append("by type:")
    for tn, (n, b) in sorted(by_type.items(), key=lambda kv: -kv[1][1]):
        lines.append(f"  {tn:9s} params={n/1e9:7.2f}B bytes={b/1e9:6.3f} GB eff_bpw={8*b/n:5.2f}")
    lines.append("")
    lines.append("attention by type:")
    for tn, b in sorted(attn_type.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {tn:9s} {b/2**20:8.1f} MiB")
    lines.append("")
    lines.append("expert by type:")
    for tn, (n, b) in sorted(by_type.items(), key=lambda kv: -kv[1][1]):
        if tn in ("IQ1_S", "IQ2_XXS", "Q2_0", "IQ2_XS", "IQ2_S", "NVFP4"):
            lines.append(f"  {tn:9s} {b/2**20:8.1f} MiB params={n/1e9:.2f}B")

    text = "\n".join(lines)
    print(text)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({
                "file": args.gguf,
                "params": total_params,
                "store_gb": total_store / 1e9,
                "bpw": 8 * total_store / total_params,
                "gb_per_token": total_tok / 1e9,
                "terms": {c: {"params": params[c], "store_gb": store[c] / 1e9,
                              "bpw": 8 * store[c] / params[c] if params[c] else 0.0,
                              "gb_per_token": per_token[c] / 1e9} for c in order},
                "by_type": {k: {"params": v[0], "bytes": v[1]} for k, v in by_type.items()},
                "bandwidth_gbs": args.bw,
            }, f, indent=2)


if __name__ == "__main__":
    main()
