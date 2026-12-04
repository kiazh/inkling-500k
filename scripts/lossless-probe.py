#!/usr/bin/env python3
"""Lossless-compression probe on real Inkling-2-Mini IQ2_XXS tensor bytes.

For each active-read class it samples <=40 MB straight out of the GGUF (seek +
chunked read, never the whole file), then measures:

  * order-0 and order-1 byte entropy
  * zstd -19 and xz -6 ratio (and compress/decompress wall time)
  * per-byte-lane entropy inside the format's block (reveals scale lanes)
  * format-aware estimates: F32 exponent/mantissa split (DFloat11 style),
    Q8_0 int8+scale split, IQ block lane split

No tensor is dequantised. Everything is measured on the exact on-disk bytes,
so a "bit-exact" claim is about those bytes.

Usage:
  python scripts/lossless-probe.py models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
      --json results/raw/lossless-2026/probe.json
"""
import argparse
import json
import lzma
import math
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_inventory as G  # noqa: E402

import numpy as np  # noqa: E402
import zstandard as zstd  # noqa: E402

MB = 1 << 20


def entropy(counts):
    counts = np.asarray(counts, dtype=np.float64)
    tot = counts.sum()
    if tot <= 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-(p * np.log2(p)).sum())


def read_span(path, data_start, off, n, chunk=4 * MB):
    out = bytearray()
    with open(path, "rb") as f:
        f.seek(data_start + off)
        left = n
        while left > 0:
            b = f.read(min(chunk, left))
            if not b:
                break
            out += b
            left -= len(b)
    return bytes(out)


def collect_class(info, spec, cap):
    """spec: list of (name_substring or exact name, type_id) picks in order."""
    path, ds = info["path"], info["data_start"]
    by_name = {t["name"]: t for t in info["tensors"]}
    want = []
    for sel, tid in spec:
        hits = [t for t in info["tensors"]
                if (t["name"] == sel or sel in t["name"]) and t["type"] == tid]
        hits.sort(key=lambda t: t["name"])
        for t in hits:
            if t["name"] not in [w["name"] for w in want]:
                want.append(t)
    blob = bytearray()
    used = []
    for t in want:
        if len(blob) >= cap:
            break
        take = min(t["bytes"], cap - len(blob))
        # read from the start of each tensor; contiguous and representative
        blob += read_span(path, ds, t["offset"], take)
        used.append({"name": t["name"], "read": take, "total": t["bytes"]})
    return bytes(blob), used


def order1_entropy(b, limit=12 * MB):
    x = np.frombuffer(b[:limit], dtype=np.uint8)
    if len(x) < 2:
        return 0.0
    pair = x[:-1].astype(np.uint16) * 256 + x[1:]
    c = np.bincount(pair, minlength=65536).reshape(256, 256)
    tot = c.sum()
    rs = c.sum(axis=1, keepdims=True)
    nz = c > 0
    # H(X|Y) = -sum p(x,y) log2 p(x,y)/p(y)
    pxy = c[nz] / tot
    py = np.broadcast_to(rs, c.shape)[nz] / tot
    return float(-(pxy * np.log2(pxy / py)).sum())


def codec(b, level_xz=6):
    t0 = time.perf_counter()
    z = zstd.ZstdCompressor(level=19).compress(b)
    t1 = time.perf_counter()
    zd = zstd.ZstdDecompressor().decompress(z, max_output_size=len(b))
    t2 = time.perf_counter()
    assert zd == b
    xz = lzma.compress(b, format=lzma.FORMAT_XZ, preset=level_xz)
    t3 = time.perf_counter()
    xd = lzma.decompress(xz)
    t4 = time.perf_counter()
    assert xd == b
    return {
        "zstd19_bytes": len(z), "zstd19_ratio": len(b) / len(z),
        "zstd19_cs": t1 - t0, "zstd19_ds": t2 - t1,
        "xz6_bytes": len(xz), "xz6_ratio": len(b) / len(xz),
        "xz6_cs": t3 - t2, "xz6_ds": t4 - t3,
    }


def lane_stats(b, block):
    n = len(b) // block
    if n < 16:
        return None
    a = np.frombuffer(b[: n * block], dtype=np.uint8).reshape(n, block)
    hs = [entropy(np.bincount(a[:, j], minlength=256)) for j in range(block)]
    return {
        "block": block,
        "nblocks": int(n),
        "lane_bits": [round(h, 4) for h in hs],
        "lane_sum_bytes_per_block": sum(hs) / 8.0,
        "lane_sum_ratio": block / (sum(hs) / 8.0) if sum(hs) else 0.0,
        "min_lane_bits": round(min(hs), 3),
        "max_lane_bits": round(max(hs), 3),
    }


def f32_stats(b):
    a = np.frombuffer(b[: len(b) // 4 * 4], dtype="<u4")
    if len(a) == 0:
        return {}
    sign = (a >> 31) & 1
    exp = (a >> 23) & 0xFF
    mant = a & 0x7FFFFF
    lo16_zero = float(((mant & 0xFFFF) == 0).mean())
    lo13_zero = float(((mant & 0x1FFF) == 0).mean())
    lo8_zero = float(((mant & 0xFF) == 0).mean())
    lo20_zero = float(((mant & 0xFFFFF) == 0).mean())
    he = entropy(np.bincount(exp, minlength=256))
    hs = entropy(np.bincount(sign, minlength=2))
    hm_hi = entropy(np.bincount((mant >> 16) & 0x7F, minlength=128))
    # DFloat11-style: sign+23 mantissa raw (3 B) + entropy-coded exponent
    est = 3.0 + (hs + he) / 8.0
    return {
        "n": int(len(a)),
        "zero_frac": float((a == 0).mean()),
        "nan_frac": float((exp == 0xFF).mean()),
        "denorm_frac": float((exp == 0).mean()),
        "H_exp_bits": round(he, 3),
        "H_sign_bits": round(hs, 3),
        "H_mant_hi7_bits": round(hm_hi, 3),
        "mant_lo8_zero": round(lo8_zero, 5),
        "mant_lo13_zero": round(lo13_zero, 5),
        "mant_lo16_zero": round(lo16_zero, 5),
        "mant_lo20_zero": round(lo20_zero, 5),
        "dfloat11_est_bytes_per_elem": round(est, 4),
        "dfloat11_est_ratio": round(4.0 / est, 4) if est else 0,
        "bf16_exact_ratio": round(lo16_zero, 5),
        "f16_exact_ratio": round(lo13_zero, 5),
    }


def f16_recode_stats(b):
    """What the class costs after the exact F32->F16 recode, plus F16 entropy.

    f16 words are read as uint16; entropy is split into sign+exponent (6 bits)
    and mantissa (10 bits) to price a DFloat11-style F16 codec.
    """
    a = np.frombuffer(b[: len(b) // 4 * 4], dtype="<u4")
    mant = a & 0x7FFFFF
    assert ((mant & 0x1FFF) == 0).all(), "not exactly F16-representable"
    f = a.view("<f4").astype("<f2")
    h = np.frombuffer(f.tobytes(), dtype="<u2")
    se = (h >> 10) & 0x3F
    mm = h & 0x3FF
    hse = entropy(np.bincount(se, minlength=64))
    hmm = entropy(np.bincount(mm, minlength=1024))
    hb = entropy(np.bincount(np.frombuffer(f.tobytes(), dtype=np.uint8),
                            minlength=256))
    fb = f.tobytes()
    return {
        "f16_bytes": len(fb),
        "H_se6_bits": round(hse, 3),
        "H_mant10_bits": round(hmm, 3),
        "H_byte_bits": round(hb, 3),
        "ideal_bits_per_elem": round(hse + hmm, 3),
        "ideal_bytes_per_elem": round((hse + hmm) / 8, 4),
        "f16_ans_ratio": round(2.0 / ((hse + hmm) / 8), 4),
    }, fb


def q8_0_stats(b):
    blk = 34
    n = len(b) // blk
    if n < 16:
        return {}
    a = np.frombuffer(b[: n * blk], dtype=np.uint8).reshape(n, blk)
    q = a[:, 2:].astype(np.int8).ravel()  # int8 two's complement
    hq = entropy(np.bincount(q.astype(np.int16) + 128, minlength=256))
    # scales: 2-byte fp16 little endian, split into byte lanes
    s0 = entropy(np.bincount(a[:, 0], minlength=256))
    s1 = entropy(np.bincount(a[:, 1], minlength=256))
    d = a[:, :2].copy().view("<f2").ravel().astype(np.float32)
    zero_blocks = float((d == 0).mean())
    # static-ANS estimate: q stream + scale bytes at their own entropy
    est = (32 * hq + s0 + s1) / 8.0
    return {
        "nblocks": int(n),
        "H_q_bits": round(hq, 3),
        "H_scale_b0_bits": round(s0, 3),
        "H_scale_b1_bits": round(s1, 3),
        "zero_scale_blocks": round(zero_blocks, 5),
        "q_abs_mean": round(float(np.abs(q.astype(np.float32)).mean()), 3),
        "ans_est_bytes_per_block": round(est, 3),
        "ans_est_ratio": round(blk / est, 4) if est else 0,
        "effective_bpw": round(est * 8 / 256, 4),
    }


def iq_stats(b, block):
    st = lane_stats(b, block)
    if st is None:
        return {}
    st["lane_head"] = st.pop("lane_bits")[:8]
    st["lane_tail"] = None
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--cap-mb", type=int, default=40)
    ap.add_argument("--json")
    ap.add_argument("--only", default=None,
                    help="comma separated class names")
    args = ap.parse_args()
    cap = args.cap_mb * MB
    info = G.parse(args.gguf)

    classes = {
        "f32_loop_ctrl": ([("loop_q_ctrl", 0), ("loop_k_ctrl", 0),
                           ("loop_v_ctrl", 0), ("loop_ffn_ctrl", 0)], f32_stats),
        "f32_dense_ffn": ([("ffn_gate_inp", 0), ("ffn_post_conv", 0)], f32_stats),
        "q8_0_attn": ([("blk.6.attn_", 8), ("blk.9.attn_", 8),
                       ("blk.12.attn_", 8), ("blk.15.attn_", 8)], q8_0_stats),
        "iq2_xxs_exps": ([("blk.5.ffn_gate_up_exps", 16)], iq_stats),
        "iq4_xs_head": ([("output.weight", 23)], iq_stats),
    }
    iq_block = {"iq2_xxs_exps": 66, "iq4_xs_head": 136}

    out = {"gguf": args.gguf, "file_bytes": info["size"],
           "data_start": info["data_start"], "classes": {}}
    print(f"file {args.gguf}  {info['size']/1e9:.3f} GB  classes cap {args.cap_mb} MB")
    print()
    hdr = (f"{'class':16s} {'sampleMB':>8s} {'H0':>5s} {'H1':>5s} "
           f"{'zstd':>5s} {'xz6':>5s} {'lane':>5s} {'zstd_dMB/s':>10s}")
    print(hdr)
    only = set(args.only.split(",")) if args.only else None
    for name, (spec, fn) in classes.items():
        if only and name not in only:
            continue
        b, used = collect_class(info, spec, cap)
        if len(b) < 1 * MB:
            print(f"{name:16s}  SKIP (sample {len(b)} B)")
            continue
        h0 = entropy(np.bincount(np.frombuffer(b, dtype=np.uint8), minlength=256))
        h1 = order1_entropy(b)
        c = codec(b)
        rec = {"bytes": len(b), "H0_bits": round(h0, 4),
               "H1_bits": round(h1, 4), "tensors": used, **c}
        if name in iq_block:
            rec["lane"] = iq_stats(b, iq_block[name])
        else:
            rec["format"] = fn(b)
        if name.startswith("f32_"):
            fst, fb = f16_recode_stats(b)
            fc = codec(fb)
            fst["codec_f16"] = {k: fc[k] for k in
                                ("zstd19_bytes", "zstd19_ratio", "zstd19_cs",
                                 "zstd19_ds", "xz6_bytes", "xz6_ratio",
                                 "xz6_ds")}
            rec["f16"] = fst
            print(f"    F16 recode: {len(fb)/1e6:.2f} MB (50.0%), "
                  f"zstd {fc['zstd19_ratio']:.3f}, xz6 {fc['xz6_ratio']:.3f}, "
                  f"ideal {fst['ideal_bytes_per_elem']:.3f} B/elem "
                  f"({fst['ideal_bits_per_elem']:.2f} bits)")
        zds = len(b) / (1 << 20) / c["zstd19_ds"] if c["zstd19_ds"] else 0
        print(f"{name:16s} {len(b)/MB:8.1f} {h0:5.3f} {h1:5.3f} "
              f"{c['zstd19_ratio']:5.3f} {c['xz6_ratio']:5.3f} "
              f"{(rec.get('lane') or {}).get('lane_sum_ratio', 0):5.3f} {zds:10.1f}")
        out["classes"][name] = rec
        if c["zstd19_ds"]:
            print(f"    zstd -19: {c['zstd19_bytes']/1e6:.2f} MB, "
                  f"compress {c['zstd19_cs']:.2f}s decompress {c['zstd19_ds']:.2f}s; "
                  f"xz6 {c['xz6_bytes']/1e6:.2f} MB, dec {c['xz6_ds']:.2f}s")
        if name in iq_block and rec.get("lane"):
            L = rec["lane"]
            print(f"    lanes block={L['block']}: sum {L['lane_sum_bytes_per_block']:.2f} B "
                  f"(ratio {L['lane_sum_ratio']:.3f}), head bits {L['lane_head']}")
        else:
            f = rec.get("format", {})
            if f:
                print(f"    format: {json.dumps(f, sort_keys=True)}")
        print()
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
