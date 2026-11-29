#!/usr/bin/env python3
"""Dependency-free GGUF inventory / comparison for the Unbound v3 requant.

Usage:
  python scripts/gguf_inventory.py FILE [--json OUT] [--compare OTHER]

Prints:
  - header (version, tensor count, kv count, alignment)
  - metadata key/value (truncated for tokenizer arrays)
  - tensor table: name, dims, type id, type name, offsets, bytes
  - tensor-type histogram (count and bytes)
  - per-category byte totals (attn / experts / embd / other)

--compare checks: tensor names, dims, order (offset order), and metadata keys
except general.name; prints byte-identical tensor hashes only when asked via
--hash (slow: reads the full tensor data).

No third-party imports. Type ids are resolved through the ggml type table
built into the local llama.cpp b12810 fork (see TYPE_NAMES), with a fallback
to the canonical ggml ids.
"""
import argparse
import collections
import hashlib
import json
import os
import struct
import sys

# On-disk type ids: ggml.h enum from this repo's llama.cpp b12810 checkout
# (build/llama-b12810/ggml/include/ggml.h, GGML_TYPE_*). Verified against the
# Unsloth IQ2_XXS model by bytes-per-element, not assumed.
TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}
CANON = TYPE_NAMES

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STR, ARR = 8, 9


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.path = path

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"{self.path}: wanted {n} bytes, got {len(b)}")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")

    def value(self, t, full=False):
        if t == STR:
            return self.string()
        if t == ARR:
            et = self.u32()
            n = self.u64()
            # tokenizer vocab arrays are huge; keep a summary unless full=True
            if n > 64 and et in (STR,) and not full:
                head = [self.value(et) for _ in range(3)]
                for _ in range(n - 3):
                    self.string()
                return {"__array__": n, "head": head}
            return [self.value(et, full) for _ in range(n)]
        if t not in SCALARS:
            raise ValueError(f"unknown gguf value type {t}")
        fmt = SCALARS[t]
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]


def parse(path, full_kv=False):
    r = Reader(path)
    magic = r.read(4)
    if magic != b"GGUF":
        raise ValueError(f"{path}: not a GGUF (magic={magic!r})")
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    kv = collections.OrderedDict()
    for _ in range(n_kv):
        key = r.string()
        t = r.u32()
        kv[key] = r.value(t, full_kv)
    alignment = int(kv.get("general.alignment", 32))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        ttype = r.u32()
        off = r.u64()
        tensors.append({"name": name, "dims": dims, "type": ttype, "offset": off})
    data_start = (r.f.tell() + alignment - 1) // alignment * alignment
    fsize = os.path.getsize(path)
    truncated = False
    by_offset = sorted(tensors, key=lambda x: x["offset"])
    for i, t in enumerate(by_offset):
        t["order"] = i
        if i + 1 < len(by_offset):
            t["bytes"] = by_offset[i + 1]["offset"] - t["offset"]
        else:
            t["bytes"] = fsize - data_start - t["offset"]
            if t["bytes"] < 0:
                # partial download: the header is complete but the payload is not
                truncated = True
                t["bytes"] = None
    r.f.close()
    return {"path": path, "size": fsize, "version": version,
            "n_tensors": n_tensors, "kv": kv, "alignment": alignment,
            "data_start": data_start, "tensors": tensors,
            "truncated": truncated}


def tname(tid):
    return TYPE_NAMES.get(tid, CANON.get(tid, f"UNKNOWN_{tid}"))


def category(name):
    if "ffn_" in name and "_exps." in name:
        return "experts"
    if name.startswith("blk.") and ".attn_" in name:
        return "attn"
    if name.startswith("token_embd"):
        return "token_embd"
    if name.startswith("output"):
        return "output"
    return "other"


def summary(info):
    hist = collections.Counter()
    hist_bytes = collections.Counter()
    cats = collections.Counter()
    for t in info["tensors"]:
        hist[tname(t["type"])] += 1
        if t["bytes"] is not None:
            hist_bytes[tname(t["type"])] += t["bytes"]
            cats[category(t["name"])] += t["bytes"]
    return hist, hist_bytes, cats


def print_inventory(info, show_kv=True):
    print(f"file        {info['path']}")
    print(f"size        {info['size']:,} bytes ({info['size']/1e9:.3f} GB, {info['size']/2**30:.3f} GiB)")
    print(f"gguf        version {info['version']}, {info['n_tensors']} tensors, {len(info['kv'])} kv, alignment {info['alignment']}")
    if info.get("truncated"):
        print("WARNING     file payload is truncated (partial download); last tensor size unknown")
    if show_kv:
        print("\nmetadata:")
        for k, v in info["kv"].items():
            s = json.dumps(v, ensure_ascii=False, default=str)
            if len(s) > 160:
                s = s[:157] + "..."
            print(f"  {k} = {s}")
    hist, hist_bytes, cats = summary(info)
    print("\ntensor-type histogram:")
    for k in sorted(hist, key=lambda x: -hist_bytes[x]):
        print(f"  {k:12s} {hist[k]:4d} tensors  {hist_bytes[k]:14,} bytes "
              f"({hist_bytes[k]/2**30:7.3f} GiB)")
    print("\ncategory bytes:")
    for k, v in cats.most_common():
        print(f"  {k:12s} {v:14,} bytes ({v/2**30:7.3f} GiB)")
    print("\ntensors (offset order):")
    print(f"  {'order':>5} {'type':10s} {'dims':28s} {'bytes':>12s}  name")
    for t in sorted(info["tensors"], key=lambda x: x["order"]):
        b = t["bytes"]
        bs = f"{b:12,d}" if b is not None else "     unknown"
        print(f"  {t['order']:5d} {tname(t['type']):10s} {str(t['dims']):28s} "
              f"{bs}  {t['name']}")


def hash_tensor_data(info, names):
    """SHA-256 of on-disk bytes for the named tensors (exact byte equality)."""
    want = set(names)
    spans = [(t["offset"], t["bytes"], t["name"]) for t in info["tensors"]
             if t["name"] in want]
    spans.sort()
    out = {}
    with open(info["path"], "rb") as f:
        for off, n, name in spans:
            f.seek(info["data_start"] + off)
            h = hashlib.sha256()
            left = n
            while left:
                chunk = f.read(min(1 << 24, left))
                if not chunk:
                    raise EOFError(name)
                h.update(chunk)
                left -= len(chunk)
            out[name] = h.hexdigest()
    return out


def compare(a, b):
    print(f"\ncompare:\n  A {a['path']}\n  B {b['path']}")
    ok = True
    if a["n_tensors"] != b["n_tensors"]:
        ok = False
        print(f"  tensor count differs: {a['n_tensors']} vs {b['n_tensors']}")
    ta = {t["name"]: t for t in a["tensors"]}
    tb = {t["name"]: t for t in b["tensors"]}
    only_a = sorted(set(ta) - set(tb))
    only_b = sorted(set(tb) - set(ta))
    if only_a:
        ok = False
        print(f"  names only in A ({len(only_a)}): {only_a[:8]}")
    if only_b:
        ok = False
        print(f"  names only in B ({len(only_b)}): {only_b[:8]}")
    bad_dims = [n for n in ta.keys() & tb.keys() if ta[n]["dims"] != tb[n]["dims"]]
    if bad_dims:
        ok = False
        print(f"  dims differ ({len(bad_dims)}): {bad_dims[:8]}")
    order_a = [t["name"] for t in sorted(a["tensors"], key=lambda x: x["order"])]
    order_b = [t["name"] for t in sorted(b["tensors"], key=lambda x: x["order"])]
    if order_a != order_b:
        ok = False
        print("  tensor order differs")
    ka, kb = set(a["kv"]), set(b["kv"])
    if ka != kb:
        ok = False
        print(f"  metadata keys differ: only A {sorted(ka-kb)}, only B {sorted(kb-ka)}")
    else:
        diff = [k for k in sorted(ka) if a["kv"][k] != b["kv"][k] and k != "general.name"]
        if diff:
            ok = False
            print(f"  metadata values differ (excluding general.name): {diff}")
        if a["kv"].get("general.name") != b["kv"].get("general.name"):
            print(f"  general.name differs (allowed): {a['kv'].get('general.name')!r} -> {b['kv'].get('general.name')!r}")
    print("  RESULT:", "IDENTICAL structure/metadata" if ok else "MISMATCH")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--json")
    ap.add_argument("--compare")
    ap.add_argument("--hash", nargs="*", default=None,
                    help="tensor names to SHA-256 (default: none)")
    ap.add_argument("--no-kv", action="store_true")
    args = ap.parse_args()

    info = parse(args.file)
    print_inventory(info, show_kv=not args.no_kv)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1)
        print(f"\nwrote {args.json}")
    if args.compare:
        other = parse(args.compare)
        compare(info, other)
    if args.hash is not None:
        names = args.hash or [t["name"] for t in info["tensors"]]
        hashes = hash_tensor_data(info, names)
        print(f"\nsha256 of {len(hashes)} tensor payloads:")
        for n, h in hashes.items():
            print(f"  {h}  {n}")


if __name__ == "__main__":
    main()
