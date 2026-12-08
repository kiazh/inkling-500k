"""Prune whole experts from a Qwen4 GGUF, keeping every remaining weight untouched.

Why: at a 262144 window this box has ~9.0 GiB of usable VRAM; after 1.69 GiB of non-expert
weights and ~1.7 GiB of q4_0 KV that leaves ~5.6 GiB for experts. UD-IQ1_S has 6.89 GiB, i.e.
17% too many, and pushing below 1.56 bpw destroys quality (q1_0 at 1.06 bpw loops, measured).
So drop experts instead of squeezing them: REAP's published 20-25% prune is near-lossless on
MoE models of this shape.

Importance proxy: the L2 norm of each expert's column in the router (`ffn_gate_inp.weight`).
That is static (no calibration run) so it is weaker than REAP's activation statistics; it is a
first pass, and the QA gate decides whether it is good enough.

Nothing is dequantized: expert slices are contiguous byte ranges, so this is byte-slicing plus
a metadata edit (expert_count, router shape).

Usage:
    python tools/prune-experts.py --keep 208 --out models/qwen4/Qwen4-35B-A3B-IQ1_S-pruned208.gguf
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "build/llama-qwen4/gguf-py"))
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHARD1 = ROOT / "models/qwen4/iq1s/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
SHARD2 = ROOT / "models/qwen4/iq1s/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
EXPERT_SUFFIXES = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
FLOAT_TYPES = {GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16}


def byte_shape(nbytes, shape):
    """gguf-py tensor shapes are GGUF order (ne0 first), but the writer expects numpy order
    with the contiguous ne0 row LAST, expressed in bytes. hc_*_inject is the trap:
    GGUF (8192, 260) Q8_0 means ne0=8192, so one row is 8704 bytes, and the shape the writer
    needs is (260, 8704) - not (8704, 260)."""
    if len(shape) == 1:
        return (nbytes,)
    outer = int(np.prod(shape[1:]))
    return tuple(int(x) for x in reversed(shape[1:])) + (nbytes // outer,)


def add_passthrough(w, t):
    """Copy a tensor unchanged, choosing the path by storage class:
      f32/f16  -> numeric array (writer infers the type)
      bf16     -> uint16 view + raw_dtype (numpy has no bf16; element shape, not byte shape)
      quantized-> uint8 bytes + byte shape (only uint8 triggers the byte-shape conversion)"""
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
        w.add_tensor(t.name, arr.reshape(-1), raw_shape=byte_shape(t.n_bytes, t.shape),
                     raw_dtype=tt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=208, help="experts to keep per layer (of 256)")
    ap.add_argument("--routing", default='',
                    help="routing.json from tools/moe-routing.py - rank experts by measured usage "
                         "instead of the router-column-norm proxy. This is the REAP-style signal.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge-router", action="store_true",
                    help="instead of dropping the router rows of pruned experts, fold each one into "
                         "the most similar surviving expert's row, weighted by measured usage. "
                         "Keeps the routing decision surface intact without keeping the expert.")
    ap.add_argument("--shard1", default=str(SHARD1))
    ap.add_argument("--shard2", default=str(SHARD2))
    args = ap.parse_args()

    t0 = time.time()
    r1 = GGUFReader(args.shard1, mode="r")
    arch = r1.fields["general.architecture"].contents()
    print(f"arch={arch} tensors={len(r1.tensors)}")

    # 1. per-layer keep indices: measured routing usage if available, else router-norm proxy
    routing = None
    counts = None
    if args.routing:
        rj = json.loads(Path(args.routing).read_text(encoding="utf-8"))
        routing = rj["ranking"]
        counts = rj.get("counts")
        print(f"using measured routing ranking ({len(routing)} layers) from {args.routing}")
    keep_by_layer: dict[int, np.ndarray] = {}
    for t in r1.tensors:
        if not t.name.endswith("ffn_gate_inp.weight"):
            continue
        layer = int(t.name.split(".")[1])
        if t.shape[1] != 256:
            continue
        if routing is not None and str(layer) in routing:
            keep = np.sort(np.array(routing[str(layer)][: args.keep], dtype=np.int64))
        else:
            w = np.asarray(t.data, dtype=np.float32).reshape(t.shape[1], t.shape[0])  # [n_expert, n_embd]
            norms = np.linalg.norm(w, axis=1)
            keep = np.sort(np.argsort(-norms)[: args.keep])
        keep_by_layer[layer] = keep
    print(f"layers with keep sets: {len(keep_by_layer)}")
    if not keep_by_layer:
        print("no routers found - abort", file=sys.stderr)
        return 2

    # 2. writer
    out = Path(args.out)
    w = GGUFWriter(str(out), arch, use_temp_file=True)
    for name, field in r1.fields.items():
        if name.startswith("GGUF.") or name.startswith("split."):
            continue                      # drop split info: output is a single file
        if name.endswith("expert_count"):
            continue                      # rewritten below
        if name == "general.architecture":
            continue                      # the writer constructor already adds it
        vtype = field.types[0]
        subtype = field.types[-1] if len(field.types) > 1 else None
        w.add_key_value(name, field.contents(), vtype, subtype)
    w.add_uint32(f"{arch}.expert_count", args.keep)

    n_pruned = n_copied = 0
    for t in r1.tensors:
        layer = int(t.name.split(".")[1]) if t.name.startswith("blk.") else -1
        is_expert = t.name.endswith(EXPERT_SUFFIXES) and len(t.shape) == 3 and t.shape[2] == 256
        if is_expert and layer in keep_by_layer:
            keep = keep_by_layer[layer]
            raw = np.asarray(t.data).reshape(-1)
            per = raw.size // 256                 # bytes per expert (contiguous along ne[2])
            sel = np.concatenate([raw[i * per:(i + 1) * per] for i in keep])
            row_bytes = t.n_bytes // (int(t.shape[1]) * int(t.shape[2]))
            # numpy order: (experts kept, ne1, bytes per ne0 row)
            w.add_tensor(t.name, sel, raw_shape=(len(keep), int(t.shape[1]), row_bytes),
                         raw_dtype=t.tensor_type)
            n_pruned += 1
        elif t.name.endswith("ffn_gate_inp.weight") and layer in keep_by_layer:
            keep = keep_by_layer[layer]
            router = np.asarray(t.data, dtype=np.float32).reshape(t.shape[1], t.shape[0])  # [256, n_embd]
            if args.merge_router and t.tensor_type in FLOAT_TYPES:
                router = router.copy()
                c = np.asarray(counts[str(layer)] if counts and str(layer) in counts
                               else np.ones(256), dtype=np.float64)
                c = np.maximum(c, 0.0) + 1e-9
                dropped = np.setdiff1d(np.arange(256), keep)
                kept_set = list(keep)
                K = router[keep]                       # [n_keep, n_embd]
                Kn = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-9)
                merged = 0
                for d in dropped:
                    sims = Kn @ (router[d] / (np.linalg.norm(router[d]) + 1e-9))
                    j = int(np.argmax(sims))           # nearest surviving expert
                    router[kept_set[j]] += (c[d] / c[kept_set[j]]) * router[d]
                    merged += 1
                print(f"  layer {layer}: merged {merged} dropped router rows into survivors")
            w2 = np.ascontiguousarray(router[keep])
            if t.tensor_type in FLOAT_TYPES:
                w.add_tensor(t.name, w2)
            else:
                w.add_tensor(t.name, w2, raw_shape=(t.shape[0], len(keep)), raw_dtype=t.tensor_type)
            n_pruned += 1
        else:
            add_passthrough(w, t)
            n_copied += 1
    print(f"core: pruned {n_pruned}, copied {n_copied}")

    # 3. engram table lives in shard 2 - include it so the output is a single complete file
    if Path(args.shard2).exists():
        r2 = GGUFReader(args.shard2, mode="r")
        for t in r2.tensors:
            add_passthrough(w, t)
            print(f"engram: {t.name} {t.shape} {t.n_bytes/2**30:.2f} GiB")
    else:
        print("WARNING: shard 2 missing - load will need --ple", file=sys.stderr)

    print("writing ...", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"done in {time.time()-t0:.0f}s -> {out} ({out.stat().st_size/2**30:.2f} GiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

