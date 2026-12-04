#!/usr/bin/env python3
"""Build a reduced-vocab DSpark draft GGUF (d2t + pruned lm head + pruned markov_w2).

Rows are copied verbatim: the target head is IQ4_XS (1224 B/token row), the
draft markov_w2 is Q4_K (144 B/token row), so pruning loses no precision.
The draft keeps the full markov_w1 embedding table (indexed by full token id).
"""
import argparse
import os
import sys

sys.path.insert(0, r"C:\Users\kiash\inkling-500k\build\llama-b12810-xkv\gguf-py")
import gguf
import numpy as np

TARGET = r"C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf"
DRAFT = r"C:\Users\kiash\inkling-500k\models\atomic\dspark-Inkling-2-Mini-Q4_K_M.gguf"
HOT = r"C:\Users\kiash\inkling-500k\results\raw\vocab-cover"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=65536)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N ids only")
    a = ap.parse_args()
    out = a.out or os.path.join(
        r"C:\Users\kiash\inkling-500k\models\atomic",
        "dspark-Inkling-2-Mini-Q4_K_M-hot%d.gguf" % a.budget)

    ids = np.fromfile(os.path.join(HOT, "hot_%d.ids" % a.budget), dtype=np.uint32).astype(np.int64)
    if a.limit:
        ids = ids[:a.limit]
    n = len(ids)
    print("hot ids", n, "range", ids.min(), ids.max())

    tr = gguf.GGUFReader(TARGET)
    dr = gguf.GGUFReader(DRAFT)
    th = next(t for t in tr.tensors if t.name == "output.weight")
    assert th.tensor_type == gguf.GGMLQuantizationType.IQ4_XS, th.tensor_type
    w2 = next(t for t in dr.tensors if t.name == "markov_w2.weight")
    b2 = next(t for t in dr.tensors if t.name == "markov_w2.bias")
    assert w2.tensor_type == gguf.GGMLQuantizationType.Q4_K, w2.tensor_type

    head = th.data[ids]          # [n, 1224] uint8
    fold = w2.data[ids]          # [n, 144] uint8
    bias = b2.data[ids].astype(np.float32)

    arch = dr.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(out, arch, use_temp_file=False)
    for name, f in dr.fields.items():
        if name == "general.architecture" or name.startswith("split.") or name.startswith("GGUF."):
            continue
        try:
            vt = f.types[0]
            sub = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
            w.add_key_value(name, f.contents(), vt, sub)
        except Exception as e:
            print("skip kv", name, e)

    skipped = {"markov_w2.weight", "markov_w2.bias"}
    for t in dr.tensors:
        if t.name in skipped:
            continue
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.add_tensor("output.weight", head, raw_dtype=gguf.GGMLQuantizationType.IQ4_XS)
    w.add_tensor("markov_w2.weight", fold, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
    w.add_tensor("markov_w2.bias", bias)
    w.add_tensor("d2t", ids.astype(np.int64))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", out, os.path.getsize(out))

    r = gguf.GGUFReader(out)
    names = [t.name for t in r.tensors]
    for k in ("output.weight", "markov_w2.weight", "markov_w2.bias", "d2t"):
        t = next(t for t in r.tensors if t.name == k)
        print(k, t.tensor_type.name, [int(x) for x in t.shape], t.data.nbytes)
    assert len(names) == len(dr.tensors) + 2  # -2 pruned, +output, +d2t
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


