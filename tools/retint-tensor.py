"""Re-encode one tensor family in a GGUF without touching anything else.

The router (`ffn_gate_inp.weight`) is F32 in this model: 42 tensors of 2048x208, about 71 MB read
on every token. `llama-quantize` refuses to touch it by design ("do not quantize expert gating
tensors"), and its COPY mode disables per-tensor overrides entirely, so it cannot do this job.

Quantization here is only possible for types gguf-py implements. F16, F32 and Q8_0 work; every
K-quant and IQ-quant raises NotImplementedError, which is why the output head (Q4_K -> IQ2_XXS)
needs the C++ quantizer instead.

Every other tensor is copied byte for byte, including its quantization, so the experts are not
requantized.

Usage:
    python tools/retint-tensor.py --in M.gguf --out N.gguf --match ffn_gate_inp --type q8_0
    python tools/retint-tensor.py --in M.gguf --out N.gguf --match ffn_gate_inp --type f16 --apply
"""
import argparse, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "build/llama-qwen4/gguf-py"))
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, quants  # noqa: E402


def byte_shape(nbytes, shape):
    """Writer shape for raw bytes: rows of ne0 last, expressed in bytes."""
    if len(shape) == 1:
        return (nbytes,)
    outer = int(np.prod(shape[1:]))
    return tuple(int(x) for x in reversed(shape[1:])) + (nbytes // outer,)


def write_raw(w, t, raw, dtype):
    w.add_tensor(t.name, raw.reshape(-1), raw_shape=byte_shape(raw.nbytes, t.shape), raw_dtype=dtype)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--match", required=True, help="substring of tensor names to retype")
    ap.add_argument("--type", dest="qtype", default="q8_0")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    target = {"q8_0": GGMLQuantizationType.Q8_0,
              "f16": GGMLQuantizationType.F16,
              "f32": GGMLQuantizationType.F32}[args.qtype.lower()]

    t0 = time.time()
    r = GGUFReader(args.src, mode="r")
    arch = r.fields["general.architecture"].contents()

    hit = [t for t in r.tensors if args.match in t.name]
    before = sum(int(t.n_bytes) for t in hit)
    print(f"matched {len(hit)} tensors, {before/2**20:.1f} MiB total")

    # estimate the encoded size before writing anything
    est = 0
    for t in hit:
        n = int(np.prod(t.shape))
        nblocks = n // 32 if target == GGMLQuantizationType.Q8_0 else n
        est += nblocks * (34 if target == GGMLQuantizationType.Q8_0 else
                          2 if target == GGMLQuantizationType.F16 else 4)
    print(f"target type {target.name}: {est/2**20:.1f} MiB  (saves {(before-est)/2**20:.1f} MiB per token read)")

    if not args.apply:
        print("dry run - add --apply to write")
        return 0

    w = GGUFWriter(args.dst, arch, use_temp_file=True)
    for name, field in r.fields.items():
        if name.startswith("GGUF.") or name.startswith("split."):
            continue
        if name == "general.architecture":
            continue
        vtype = field.types[0]
        subtype = field.types[-1] if len(field.types) > 1 else None
        w.add_key_value(name, field.contents(), vtype, subtype)

    changed = 0
    for t in r.tensors:
        if args.match in t.name:
            flat = np.asarray(t.data, dtype=np.float32).reshape(-1)
            if target in (GGMLQuantizationType.Q8_0,):
                enc = quants.quantize(flat, target)
                write_raw(w, t, np.ascontiguousarray(enc), target)
            elif target == GGMLQuantizationType.F16:
                w.add_tensor(t.name, flat.astype(np.float16).reshape(tuple(int(x) for x in reversed(t.shape))))
            else:
                w.add_tensor(t.name, flat.reshape(tuple(int(x) for x in reversed(t.shape))))
            changed += 1
        else:
            arr = np.asarray(t.data)
            nshape = tuple(int(x) for x in reversed(t.shape))
            tt = t.tensor_type
            if tt == GGMLQuantizationType.F32:
                w.add_tensor(t.name, arr.view(np.float32).reshape(nshape))
            elif tt == GGMLQuantizationType.F16:
                w.add_tensor(t.name, arr.view(np.float16).reshape(nshape))
            elif tt == GGMLQuantizationType.BF16:
                w.add_tensor(t.name, arr.view(np.uint16).reshape(nshape), raw_dtype=tt)
            else:
                write_raw(w, t, arr, tt)

    print(f"writing ... ({changed} tensors retyped, {len(r.tensors)-changed} copied)")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    out = Path(args.dst)
    print(f"done in {time.time()-t0:.0f}s -> {out} ({out.stat().st_size/2**30:.2f} GiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
