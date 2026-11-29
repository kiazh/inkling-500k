#!/usr/bin/env python3
"""Targeted GGUF surgery: Q8_0 -> BF16 for the 32 BF16-only Unbound tensors.

Why: the engine's decode loader hard-requires GGML type 30 (BF16) for
  blk.{0..23}.attn_sink_proj.weight            [2304, 24]
  blk.{5,11,17,23}.attn_{k,v}_conv_proj.weight [2304, 32]
The Unbound v3 source stores them as Q8_0 (type 8). Everything else in the
file is already acceptable. This script rewrites exactly those 32 tensors and
nothing else:

  * header: patches 32 type words and the offset words that move; every other
    header byte is unchanged, including all metadata (general.name stays the
    same; the derived file name carries the variant).
  * payload: unchanged tensors are copied byte-for-byte, including their
    alignment padding; the 32 targets are dequantized Q8_0 -> BF16 with the
    same fp32->bf16 rounding as ggml_compute_fp32_to_bf16.
  * offsets: recomputed in original offset order; all remain 32-byte aligned
    because both Q8_0 and BF16 sizes here are multiples of 32.
  * EOF: the last tensor's payload ends exactly at the end of the file.

It then re-opens both files and verifies names, dims, order, types, metadata,
layout, EOF, and SHA-256 of all 704 tensor payloads (672 must be identical).
It writes a JSON+TSV manifest and never writes the 8 GB model to git.

No GPU, no inference. Pure CPU/disk.

Usage:
  python scripts/gguf_bf16_surgery.py \
    --src models/Inkling-2-Mini-Unbound-v3-IQ2_XS-500K.gguf \
    --dst models/Inkling-2-Mini-Unbound-v3-IQ2_XS-500K-BF16sink.gguf \
    --manifest results/unbound-v3/bf16sink-manifest.json \
    --tsv results/unbound-v3/bf16sink-manifest.tsv
"""
import argparse
import hashlib
import json
import os
import struct
import sys

Q8_0, BF16 = 8, 30
TYPE_LAYOUT = {
    0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    19: (256, 50), 22: (256, 82), 23: (256, 136), 30: (1, 2),
    40: (64, 36), 42: (64, 18),
}
TYPE_NAME = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K",
             14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
             19: "IQ1_S", 22: "IQ2_S", 23: "IQ4_XS", 30: "BF16",
             40: "NVFP4", 42: "Q2_0"}
SINK = "attn_sink_proj.weight"
CONV = ("attn_k_conv_proj.weight", "attn_v_conv_proj.weight")


def log(msg):
    print(msg, flush=True)


def align(n, a):
    return (n + a - 1) // a * a


def elems(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def logical_nbytes(t):
    ne0 = t["dims"][0]
    rows = elems(t["dims"][1:])
    block, tsize = TYPE_LAYOUT[t["type"]]
    if ne0 % block:
        raise SystemExit(f"{t['name']}: ne0={ne0} not divisible by {block}")
    return rows * (ne0 // block) * tsize


def is_target(name):
    if name.endswith(SINK):
        return True
    return any(name.endswith(s) for s in CONV)


# ---------------------------------------------------------------- header scan
def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError(f"wanted {n}, got {len(b)}")
    return b


def rd_u32(f):
    return struct.unpack("<I", read_exact(f, 4))[0]


def rd_u64(f):
    return struct.unpack("<Q", read_exact(f, 8))[0]


def rd_str(f):
    return read_exact(f, rd_u64(f)).decode("utf-8", "replace")


def skip_value(f, t):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}
    if t == 8:
        f.seek(rd_u64(f), 1)
    elif t == 9:
        et = rd_u32(f)
        n = rd_u64(f)
        for _ in range(n):
            skip_value(f, et)
    elif t in fixed:
        f.seek(fixed[t], 1)
    else:
        raise SystemExit(f"unknown GGUF value type {t}")


def scan_positions(path):
    """Return name -> (type_pos, offset_pos) in header order + header_end."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF")
        version = rd_u32(f)
        if version != 3:
            raise SystemExit(f"expected GGUF v3, got {version}")
        n_tensors = rd_u64(f)
        n_kv = rd_u64(f)
        for _ in range(n_kv):
            rd_str(f)
            skip_value(f, rd_u32(f))
        pos = {}
        for _ in range(n_tensors):
            name = rd_str(f)
            nd = rd_u32(f)
            dims = [rd_u64(f) for _ in range(nd)]
            type_pos = f.tell()
            ty = rd_u32(f)
            offset_pos = f.tell()
            off = rd_u64(f)
            pos[name] = {"type_pos": type_pos, "offset_pos": offset_pos,
                         "type": ty, "offset": off, "dims": dims,
                         "header_order": len(pos)}
        return pos, f.tell(), n_tensors


# ------------------------------------------------------------- Q8_0 -> BF16
def fp32_to_bf16(u):
    """ggml_compute_fp32_to_bf16, including the NaN quieting branch."""
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 64) & 0xFFFF
    return (u + (0x7FFF + ((u >> 16) & 1))) >> 16


def dequant_q8_0_tensor(src_f, src_offset, dims, data_start):
    """Read one Q8_0 tensor and return its BF16 bytes."""
    ne0 = dims[0]
    rows = elems(dims[1:])
    nblocks = ne0 // 32
    row_bytes = nblocks * 34
    src_f.seek(data_start + src_offset)
    raw = read_exact(src_f, rows * row_bytes)
    out = bytearray(rows * ne0 * 2)
    half = struct.Struct("<e")
    i8 = struct.Struct("<32b")
    u32 = struct.Struct("<I")
    u16 = struct.Struct("<H")
    oi = 0
    for r in range(rows):
        base = r * row_bytes
        for b in range(nblocks):
            off = base + b * 34
            d = half.unpack_from(raw, off)[0]
            qs = i8.unpack_from(raw, off + 2)
            for q in qs:
                bits = u32.unpack(struct.pack("<f", d * q))[0]
                out[oi:oi + 2] = u16.pack(fp32_to_bf16(bits))
                oi += 2
    return bytes(out), hashlib.sha256(out).hexdigest(), \
        hashlib.sha256(raw).hexdigest()


# ------------------------------------------------------------------- helpers
def sha256_file(path, chunk=1 << 23):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def hash_logical(path, data_start, offset, nbytes, chunk=1 << 23):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(data_start + offset)
        left = nbytes
        while left:
            b = f.read(min(chunk, left))
            if not b:
                raise EOFError(f"{path}: short tensor at {offset}")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--max-gb", type=float, default=8.4)
    ap.add_argument("--plan-only", action="store_true",
                    help="validate targets and print the projected size, write nothing")
    args = ap.parse_args()

    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "gguf_inventory", os.path.join(here, "gguf_inventory.py"))
    inv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inv)

    src = inv.parse(args.src, full_kv=True)
    n = src["n_tensors"]
    data_start = src["data_start"]
    alignment = src["alignment"]
    log(f"source {args.src}")
    log(f"size {src['size']:,}  tensors {n}  data_start {data_start}  align {alignment}")

    by_name = {t["name"]: t for t in src["tensors"]}
    targets = {name for name in by_name if is_target(name)}
    if len(targets) != 32:
        raise SystemExit(f"expected 32 targets, found {len(targets)}")
    for name in targets:
        t = by_name[name]
        if t["type"] != Q8_0:
            raise SystemExit(f"{name}: expected Q8_0, got {TYPE_NAME.get(t['type'])}")
        if t["dims"] not in ([2304, 24], [2304, 32]):
            raise SystemExit(f"{name}: unexpected dims {t['dims']}")

    positions, header_end, n_header = scan_positions(args.src)
    if n_header != n or set(positions) != set(by_name):
        raise SystemExit("header scan and inventory disagree")
    for name, p in positions.items():
        t = by_name[name]
        if p["type"] != t["type"] or p["offset"] != t["offset"] or p["dims"] != t["dims"]:
            raise SystemExit(f"header scan mismatch for {name}")

    # New layout, in original offset order.
    order = sorted(src["tensors"], key=lambda t: t["offset"])
    running = 0
    for i, t in enumerate(order):
        t["old_size"] = logical_nbytes(t)
        if i + 1 < len(order):
            old_span = order[i + 1]["offset"] - t["offset"]
        else:
            old_span = src["size"] - data_start - t["offset"]
        t["old_span"] = old_span
        if old_span < t["old_size"]:
            raise SystemExit(f"{t['name']}: span {old_span} < logical {t['old_size']}")
        t["is_target"] = t["name"] in targets
        if t["is_target"]:
            t["new_size"] = elems(t["dims"]) * 2
            t["new_span"] = t["new_size"]
            if t["new_span"] % alignment:
                raise SystemExit(f"{t['name']}: BF16 size not aligned")
        else:
            t["new_size"] = t["old_size"]
            t["new_span"] = t["old_span"]
        t["new_offset"] = running
        running += t["new_span"]
    expected_size = data_start + running
    growth = expected_size - src["size"]
    log(f"targets 32 (24 sink + 8 k/v conv_proj), growth {growth:,} bytes")
    log(f"expected output {expected_size:,} bytes = {expected_size/1e9:.4f} GB")
    if expected_size / 1e9 > args.max_gb:
        raise SystemExit(f"output would exceed {args.max_gb} GB")
    if args.plan_only:
        for t in sorted(order, key=lambda x: x["offset"]):
            if t["is_target"]:
                log(f"  {t['name']}: {TYPE_NAME[t['type']]} {t['old_size']:,} -> "
                    f"BF16 {t['new_size']:,} at {t['new_offset']:,}")
        log(f"plan-only: projected {expected_size:,} bytes ({expected_size/1e9:.4f} GB)")
        return

    # Patch header in place: 32 type words and the offset words that move.
    with open(args.src, "rb") as f:
        header = bytearray(read_exact(f, data_start))
    patched = bytearray(header)
    moved = 0
    type_patches = 0
    for t in order:
        p = positions[t["name"]]
        if t["is_target"]:
            if patched[p["type_pos"]:p["type_pos"] + 4] != struct.pack("<I", Q8_0):
                raise SystemExit(f"{t['name']}: type word is not Q8_0")
            struct.pack_into("<I", patched, p["type_pos"], BF16)
            type_patches += 1
        old_off = struct.unpack_from("<Q", patched, p["offset_pos"])[0]
        if old_off != t["new_offset"]:
            struct.pack_into("<Q", patched, p["offset_pos"], t["new_offset"])
            moved += 1
    if type_patches != 32:
        raise SystemExit(f"type patches {type_patches} != 32")

    allowed = set()
    for name, p in positions.items():
        allowed.update(range(p["offset_pos"], p["offset_pos"] + 8))
        if name in targets:
            allowed.update(range(p["type_pos"], p["type_pos"] + 4))
    diffs = [i for i in range(len(header)) if header[i] != patched[i]]
    if any(i not in allowed for i in diffs):
        raise SystemExit("header diff outside the type/offset fields")
    log(f"header: {len(diffs)} bytes changed ({type_patches} type, {moved} offsets), "
        f"metadata bytes unchanged")

    # Write header + payload in offset order.
    src_hashes = {}
    dst_hashes = {}
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    with open(args.src, "rb") as sf, open(args.dst, "wb") as df:
        df.write(patched)
        if df.tell() != data_start:
            raise SystemExit("header length changed")
        for i, t in enumerate(order):
            if t["is_target"]:
                data, new_hash, old_hash = dequant_q8_0_tensor(
                    sf, t["offset"], t["dims"], data_start)
                if len(data) != t["new_size"]:
                    raise SystemExit(f"{t['name']}: BF16 size {len(data)} != {t['new_size']}")
                df.write(data)
                src_hashes[t["name"]] = old_hash
                dst_hashes[t["name"]] = new_hash
            else:
                sf.seek(data_start + t["offset"])
                remaining = t["old_span"]
                logical_left = t["old_size"]
                h = hashlib.sha256()
                while remaining:
                    b = sf.read(min(1 << 23, remaining))
                    if not b:
                        raise EOFError(t["name"])
                    df.write(b)
                    if logical_left:
                        take = min(len(b), logical_left)
                        h.update(b[:take])
                        logical_left -= take
                    remaining -= len(b)
                if logical_left:
                    raise SystemExit(f"{t['name']}: short read")
                src_hashes[t["name"]] = h.hexdigest()
                dst_hashes[t["name"]] = h.hexdigest()
            if df.tell() != data_start + t["new_offset"] + t["new_span"]:
                raise SystemExit(f"{t['name']}: write position drift")
        df.flush()
        os.fsync(df.fileno())
        if df.tell() != expected_size:
            raise SystemExit(f"EOF {df.tell()} != expected {expected_size}")

    log(f"wrote {args.dst} ({expected_size:,} bytes)")

    # ---------------- independent verification ----------------
    dst = inv.parse(args.dst, full_kv=True)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        log(("PASS " if ok else "FAIL ") + name + ((" - " + detail) if detail else ""))
        return ok

    ok = True
    ok &= check("tensor count", dst["n_tensors"] == n, f"{n} -> {dst['n_tensors']}")
    src_order = [t["name"] for t in sorted(src["tensors"], key=lambda x: x["offset"])]
    dst_order = [t["name"] for t in sorted(dst["tensors"], key=lambda x: x["offset"])]
    ok &= check("names and offset order identical", src_order == dst_order)
    sd = {t["name"]: t["dims"] for t in src["tensors"]}
    dd = {t["name"]: t["dims"] for t in dst["tensors"]}
    ok &= check("dims identical", all(sd[k] == dd[k] for k in sd))
    ok &= check("data_start unchanged", dst["data_start"] == data_start)
    ok &= check("alignment unchanged", dst["alignment"] == alignment)

    bad_type = []
    for t in dst["tensors"]:
        want = BF16 if t["name"] in targets else by_name[t["name"]]["type"]
        if t["type"] != want:
            bad_type.append(f"{t['name']}: {t['type']} != {want}")
    ok &= check("types: 32 BF16, 672 unchanged", not bad_type, bad_type[:5])

    ka = set(src["kv"])
    kb = set(dst["kv"])
    ok &= check("metadata keys identical", ka == kb, f"{len(ka)} keys")
    same_kv = all(src["kv"][k] == dst["kv"][k] for k in ka & kb)
    ok &= check("metadata values identical (full arrays)", same_kv)

    # Layout: aligned, increasing, non-overlapping, payload ends at EOF.
    layout_bad = []
    prev_end = 0
    for t in sorted(dst["tensors"], key=lambda x: x["offset"]):
        if t["offset"] % alignment:
            layout_bad.append(f"{t['name']} unaligned")
        if t["offset"] < prev_end:
            layout_bad.append(f"{t['name']} overlap")
        prev_end = t["offset"] + logical_nbytes(t)
    last = max(dst["tensors"], key=lambda x: x["offset"])
    last_end = data_start + last["offset"] + logical_nbytes(last)
    if last_end != dst["size"]:
        layout_bad.append(f"payload ends {last_end}, file {dst['size']}")
    ok &= check("offsets aligned, non-overlapping, payload ends at EOF",
                not layout_bad, layout_bad[:5])

    # SHA-256 of every tensor payload, from disk, both files.
    mism = []
    for t in sorted(dst["tensors"], key=lambda x: x["offset"]):
        name = t["name"]
        nb = logical_nbytes(t)
        hs = hash_logical(args.src, src["data_start"], by_name[name]["offset"], nb)
        hd = hash_logical(args.dst, dst["data_start"], t["offset"], nb)
        if name in targets:
            if hs == hd:
                mism.append(f"{name}: target bytes did not change")
        else:
            if hs != hd:
                mism.append(f"{name}: unchanged tensor hash differs")
    ok &= check("672 unchanged tensors byte-identical; 32 targets changed",
                not mism, mism[:5])

    out_sha = sha256_file(args.dst)
    src_sha = sha256_file(args.src)
    ok &= check(f"size <= {args.max_gb} GB", dst["size"] / 1e9 <= args.max_gb,
                f"{dst['size']:,} bytes = {dst['size']/1e9:.4f} GB = {dst['size']/2**30:.4f} GiB")

    rows = []
    target_rows = []
    for t in sorted(dst["tensors"], key=lambda x: x["offset"]):
        name = t["name"]
        old = by_name[name]
        nb = logical_nbytes(t)
        row = [name, ",".join(str(d) for d in t["dims"]),
               TYPE_NAME[old["type"]], TYPE_NAME[t["type"]],
               str(old["offset"]), str(t["offset"]),
               str(logical_nbytes(old)), str(nb),
               src_hashes[name], dst_hashes[name],
               "target" if name in targets else "same"]
        rows.append(row)
        if name in targets:
            target_rows.append(row)

    manifest = {
        "source": os.path.abspath(args.src),
        "source_size": src["size"],
        "source_sha256": src_sha,
        "output": os.path.abspath(args.dst),
        "output_size": dst["size"],
        "output_gb": dst["size"] / 1e9,
        "output_gib": dst["size"] / 2**30,
        "output_sha256": out_sha,
        "max_gb": args.max_gb,
        "fits": dst["size"] / 1e9 <= args.max_gb,
        "n_tensors": dst["n_tensors"],
        "targets": 32,
        "target_rule": {
            "blk.{0..23}.attn_sink_proj.weight": "Q8_0 -> BF16",
            "blk.{5,11,17,23}.attn_{k,v}_conv_proj.weight": "Q8_0 -> BF16",
        },
        "growth_bytes": growth,
        "header_bytes_changed": len(diffs),
        "type_words_changed": type_patches,
        "offset_words_changed": moved,
        "data_start": data_start,
        "alignment": alignment,
        "checks": checks,
        "ok": ok,
    }
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    with open(args.tsv, "w", encoding="utf-8", newline="\n") as f:
        f.write("name\tdims\told_type\tnew_type\told_offset\tnew_offset\t"
                "old_bytes\tnew_bytes\told_sha256\tnew_sha256\tchanged\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    log(f"manifest {args.manifest}")
    log(f"tsv      {args.tsv}")
    log(f"output sha256 {out_sha}")
    log("RESULT: " + ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
