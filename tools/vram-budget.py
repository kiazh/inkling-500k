"""Report the VRAM-relevant byte split of a Qwen4 GGUF, and the expert count that fits a budget.

The audit of this project found the README claiming "5.11 GiB of experts at 152 experts" when the
file actually held 4.34 GiB. Both were wrong for the *deciding* question, which is: at 262144 with
q4_0 KV, how many experts fit in the ~9426 MiB the card reports free? This prints that directly.

All sizes are computed from the GGUF tensor index (shape x quantised block size), so they are
derived from the file rather than from a launcher comment.

Usage:
    python tools/vram-budget.py models/qwen4/Qwen4-35B-A3B-IQ1S-r208.gguf
    python tools/vram-budget.py <file> --ctx 262144 --free-mib 9426
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "build/llama-qwen4/gguf-py"))
from gguf import GGUFReader  # noqa: E402

MIB = 1024 * 1024


def nbytes(t) -> int:
    """Exact stored size: gguf-py keeps the raw tensor bytes."""
    return int(t.n_bytes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--free-mib", type=int, default=9426,
                    help="what llama.cpp reports free at load time (Vulkan0 line)")
    ap.add_argument("--kv-mib-per-k-token", type=float, default=0.0,
                    help="override measured KV; default scales the measured 1800 MiB @ 262144")
    args = ap.parse_args()

    r = GGUFReader(args.gguf)
    experts = other = engram = 0
    n_expert = None
    for t in r.tensors:
        n = nbytes(t)
        if t.name == "per_layer_token_embd.weight":
            engram += n
        elif "ffn" in t.name and ("exps" in t.name or "gate_inp" in t.name):
            experts += n
        else:
            other += n
        if t.name.endswith("ffn_gate_inp.weight") and t.shape[1] == 256:
            n_expert = int(t.shape[0])

    meta = r.fields.get("qwen4exp.expert_count")
    if meta is not None:
        n_expert = int(list(meta.parts[-1])[-1]) if hasattr(meta.parts[-1], "__len__") else int(meta.parts[-1])

    # measured on this box at 262144, q4_0 K and V: 1440 attention + 360 indexer
    kv = args.kv_mib_per_k_token * args.ctx / 1000 if args.kv_mib_per_k_token else 1800 * args.ctx / 262144
    fixed = 63 + 5 + 45          # RS state + rotation buffers + host compute
    compute_ub256 = 288

    gpu_weights = (experts + other) / MIB
    print(f"{Path(args.gguf).name}   expert_count={n_expert}")
    print(f"  experts            {experts/MIB:8.1f} MiB")
    print(f"  other weights      {other/MIB:8.1f} MiB")
    print(f"  engram (CPU)       {engram/MIB:8.1f} MiB  <- -ot per_layer_token_embd=CPU")
    print(f"  GPU weights        {gpu_weights:8.1f} MiB")
    print(f"  KV @ {args.ctx}     {kv:8.1f} MiB  (q4_0 K+V, measured)")
    print()

    per_expert = experts / n_expert / MIB if n_expert else 0.0
    print(f"{'ub':>5} {'compute':>8} {'total':>8} {'margin':>8}  fits?")
    for ub, comp in ((256, compute_ub256), (128, compute_ub256 / 2), (64, compute_ub256 / 3)):
        total = gpu_weights + kv + fixed + comp
        margin = args.free_mib - total
        print(f"{ub:>5} {comp:8.0f} {total:8.0f} {margin:8.0f}  {'YES' if margin > 0 else 'no'}")

    if per_expert:
        print(f"\nper expert (all layers): {per_expert:.2f} MiB")
        for ub, comp in ((256, compute_ub256), (128, compute_ub256 / 2), (64, compute_ub256 / 3)):
            room = args.free_mib - (other / MIB) - kv - fixed - comp
            print(f"  with -ub {ub}: experts can use {room:.0f} MiB -> "
                  f"{int(room // per_expert)} experts of 256 fit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
