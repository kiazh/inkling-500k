#!/usr/bin/env python3
"""CPU gate: does WINA/TEAL element sparsity survive our block formats?

Reads real GGUF Q8_0/Q6_K dense matrices and a real layer input
(results/raw/layer-seq/pair0/xin.bin, 2304 f32) and compares, at the same
fraction of dropped weight columns:

  elem  - drop the lowest |x_i| * ||W[:,i]|| elements (the paper's ideal)
  block - drop the lowest aggregate-score blocks at the format's block size
          (Q8_0 = 32 values, Q6_K = 16-value scale groups)

Reports the relative output error ||Wx - W(x*mask)|| / ||Wx|| and the
fraction of score energy removed. No GPU, no build.

Usage:
  python scripts/wina-block-gate.py
  python scripts/wina-block-gate.py --gguf models/....gguf --xin results/raw/layer-seq/pair0/xin.bin
"""
import argparse
import os
import struct

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GGUF = os.path.join(ROOT, "models", "Inkling-2-Mini-UD-IQ2_XXS.gguf")
DEFAULT_XIN = os.path.join(ROOT, "results", "raw", "layer-seq", "pair0", "xin.bin")

TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}


def read_gguf(path):
    """Minimal GGUF header/tensor-table reader (same layout as gguf_inventory.py)."""
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    f.read(4)  # version
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]

    def u32():
        return struct.unpack("<I", f.read(4))[0]

    def u64():
        return struct.unpack("<Q", f.read(8))[0]

    def string():
        return f.read(u64()).decode("utf-8", "replace")

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            et = u32()
            n = u64()
            if n > 64:  # skip tokenizer arrays
                for _ in range(n):
                    if et == 8:
                        f.read(u64())
                    else:
                        f.read({0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                                10: 8, 11: 8, 12: 8}[et])
                return None
            return [value(et) for _ in range(n)]
        return struct.unpack({0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I",
                              5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
                              12: "<d"}[t], f.read({0: 1, 1: 1, 2: 2, 3: 2,
                                                    4: 4, 5: 4, 6: 4, 7: 1,
                                                    10: 8, 11: 8, 12: 8}[t]))[0]

    kv = {}
    for _ in range(n_kv):
        k = string()
        kv[k] = value(u32())
    tensors = {}
    for _ in range(n_tensors):
        name = string()
        nd = u32()
        dims = [u64() for _ in range(nd)]
        tensors[name] = {"dims": dims, "type": u32(), "offset": u64()}
    align = int(kv.get("general.alignment", 32))
    data_start = (f.tell() + align - 1) // align * align
    f.close()
    return tensors, data_start


def deq_q8_0(raw, ncols):
    raw = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    d = raw[:, :2].copy().view(np.float16).reshape(-1).astype(np.float32)
    q = raw[:, 2:].copy().view(np.int8).astype(np.float32)
    return (d[:, None] * q).reshape(-1)


def deq_q6_k(raw, ncols):
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 210)
    out = np.empty((blocks.shape[0], 256), np.float32)
    for bi, b in enumerate(blocks):
        ql = b[0:128].astype(np.int32)
        qh = b[128:192].astype(np.int32)
        sc = np.frombuffer(b[192:208].tobytes(), np.int8).astype(np.float32)
        d = np.frombuffer(b[208:210].tobytes(), np.float16)[0].astype(np.float32)
        y = np.empty(256, np.float32)
        for n in range(0, 256, 128):
            qo, ho, so = n // 2, n // 4, n // 16
            for l in range(32):
                is_ = l // 16
                q1 = ((ql[qo + l] & 0xF) | (((qh[ho + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[qo + l + 32] & 0xF) | (((qh[ho + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[qo + l] >> 4) | (((qh[ho + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[qo + l + 32] >> 4) | (((qh[ho + l] >> 6) & 3) << 4)) - 32
                y[n + l + 0] = d * sc[so + is_ + 0] * q1
                y[n + l + 32] = d * sc[so + is_ + 2] * q2
                y[n + l + 64] = d * sc[so + is_ + 4] * q3
                y[n + l + 96] = d * sc[so + is_ + 6] * q4
        out[bi] = y
    return out.reshape(-1)


def load_matrix(name, tensors, data_start, f):
    t = tensors[name]
    ncols = t["dims"][0]
    nrows = int(np.prod(t["dims"][1:]))
    f.seek(data_start + t["offset"])
    if t["type"] == 8:
        flat = deq_q8_0(f.read(nrows * (ncols // 32) * 34), ncols)
        block = 32
    elif t["type"] == 14:
        flat = deq_q6_k(f.read(nrows * (ncols // 256) * 210), ncols)
        block = 16
    elif t["type"] == 0:
        flat = np.frombuffer(f.read(nrows * ncols * 4), np.float32).copy()
        block = 1
    else:
        raise ValueError(TYPE_NAMES.get(t["type"], t["type"]))
    return flat.reshape(nrows, ncols), block


def eval_matrix(W, x, block, fracs):
    c = np.linalg.norm(W, axis=0)
    s = np.abs(x) * c
    y = W @ x
    yn = np.linalg.norm(y)
    total = np.sum(s ** 2)
    order = np.argsort(s)
    nb = len(s) // block
    sb = (s[:nb * block].reshape(nb, block) ** 2).sum(1)
    border = np.argsort(sb)
    rows = []
    for frac in fracs:
        k = int(round(frac * len(s)))
        mask = np.ones(len(s), np.float32)
        mask[order[:k]] = 0
        e = np.linalg.norm(y - W @ (x * mask)) / yn
        ed = np.sum(s[order[:k]] ** 2) / total
        kb = int(round(frac * nb))
        mask = np.ones(len(s), np.float32)
        for b in border[:kb]:
            mask[b * block:(b + 1) * block] = 0
        b_err = np.linalg.norm(y - W @ (x * mask)) / yn
        bd = np.sum(sb[border[:kb]]) / total
        rows.append((frac, e, ed, b_err, bd, b_err / max(e, 1e-12)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--xin", default=DEFAULT_XIN)
    ap.add_argument("--layers", default="blk.0,blk.6")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "raw", "wina-block", "gate.txt"))
    args = ap.parse_args()

    tensors, ds = read_gguf(args.gguf)
    x = np.fromfile(args.xin, np.float32)
    print(f"xin {x.shape} norm {np.linalg.norm(x):.6f} min/max {x.min():.4f}/{x.max():.4f}")
    f = open(args.gguf, "rb")
    fracs = [0.05, 0.10, 0.20, 0.25, 0.30, 0.40]
    lines = []
    for layer in args.layers.split(","):
        for suffix in ["attn_k", "attn_v", "attn_q", "attn_gate"]:
            name = f"{layer}.{suffix}.weight"
            if name not in tensors:
                continue
            W, block = load_matrix(name, tensors, ds, f)
            if W.shape[1] != x.shape[0]:
                continue
            rows = eval_matrix(W, x, block, fracs)
            head = (f"{name} {W.shape} {TYPE_NAMES[tensors[name]['type']]} block={block}")
            print("\n" + head)
            print("  frac  elem_err  elem_E_drop  block_err  block_E_drop  ratio")
            lines.append(head)
            for frac, e, ed, b, bd, r in rows:
                print(f"  {frac:4.2f}  {e:8.4f}  {ed:10.4f}  {b:9.4f}  {bd:12.4f}  {r:5.2f}x")
                lines.append(f"{frac:.2f} {e:.6f} {ed:.6f} {b:.6f} {bd:.6f} {r:.3f}")
    f.close()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as o:
        o.write("\n".join(lines) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
