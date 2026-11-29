#!/usr/bin/env python3
"""Build the llama-quantize tensor-type rules for the Unbound v3 500K requant.

Reads a gguflib-free inventory JSON produced by scripts/gguf_inventory.py and
writes:
  * a --tensor-type-file rule list (an exact, anchored regex per tensor)
  * a plan JSON with the projected type histogram and byte total

Policy (the 500K fit):
  attn_q, attn_k, attn_v, attn_output, attn_gate -> Q8_0
  ffn_gate_up_exps                              -> IQ2_XS (or --expert-type)
  ffn_down_exps                                 -> Q2_0 because ne[0]=1152 is
                                                   not divisible by the 256
                                                   block of IQ2_XS/IQ2_XXS;
                                                   Q2_0 is 2.25 bpw, block 64,
                                                   and is in the engine.
  token_embd, output                            -> IQ4_XS
  everything else                               -> exactly the source type
                                                   (F32/Q8_0/BF16/... copied)

Every tensor gets an explicit rule, so the positional fallback type is never
used. This is deliberate: a fallback would silently quantize attn_rel,
attn_sink_proj, or loop controllers to 2 bits.

Usage:
  python scripts/unbound_v3_rules.py SOURCE_INVENTORY.json --out-dir work
"""
import argparse
import importlib.util
import json
import os
import re
import sys


def _load_inventory_module():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_inventory.py")
    spec = importlib.util.spec_from_file_location("gguf_inventory", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_INV = _load_inventory_module()

# ggml on-disk type sizes (blocks per row, bytes per block), from
# build/llama-b12810/ggml/src/ggml-common.h and ggml.c type traits.
TYPE_SPEC = {
    "f32":    (1, 4),
    "f16":    (1, 2),
    "bf16":   (1, 2),
    "q8_0":   (32, 34),
    "q6_k":   (256, 210),
    "q5_k":   (256, 176),
    "q4_k":   (256, 144),
    "q3_k":   (256, 110),
    "q2_k":   (256, 84),
    "iq4_xs": (256, 136),
    "iq4_nl": (32, 18),
    "iq3_xxs": (256, 98),
    "iq3_s":  (256, 110),
    "iq2_xxs": (256, 66),
    "iq2_xs": (256, 74),
    "iq2_s":  (256, 82),
    "iq1_s":  (256, 50),
    "iq1_m":  (256, 56),
    "q2_0":   (64, 18),
    "q1_0":   (128, 18),
    "nvfp4":  (16, 9),
}
# Type names as they appear in the inventory.
TYPE_NAME = {
    "F32": "f32", "F16": "f16", "BF16": "bf16", "Q8_0": "q8_0",
    "Q6_K": "q6_k", "Q5_K": "q5_k", "Q4_K": "q4_k", "Q3_K": "q3_k",
    "Q2_K": "q2_k", "IQ4_XS": "iq4_xs", "IQ4_NL": "iq4_nl",
    "IQ3_XXS": "iq3_xxs", "IQ3_S": "iq3_s", "IQ2_XXS": "iq2_xxs",
    "IQ2_XS": "iq2_xs", "IQ2_S": "iq2_s", "IQ1_S": "iq1_s",
    "IQ1_M": "iq1_m", "Q2_0": "q2_0", "Q1_0": "q1_0", "NVFP4": "nvfp4",
}
# Kernels that exist in the Rust/Vulkan engine (parent session, 2026-11-29).
# Q1_0/F16/IQ4_NL are intentionally not used by this recipe.
ENGINE_SUPPORTED = {
    "f32", "bf16", "q8_0", "q6_k", "q5_k", "q4_k", "iq4_xs",
    "iq3_xxs", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "q2_0", "nvfp4",
}
ATTN_FIVE = {"attn_q", "attn_k", "attn_v", "attn_output", "attn_gate"}


def elems(t):
    n = 1
    for d in t["dims"]:
        n *= d
    return n


def tensor_bytes(t, tname):
    """Exact payload bytes for the given ggml type (rows * row_size)."""
    block, tsize = TYPE_SPEC[tname]
    n_per_row = t["dims"][0]
    if n_per_row % block:
        raise ValueError(f"{t['name']}: ne0={n_per_row} not divisible by {block} for {tname}")
    rows = elems(t) // n_per_row
    return rows * (n_per_row // block) * tsize


def category(name):
    suffix = name.split(".")[-2] if name.startswith("blk.") else name
    if name.endswith("ffn_gate_up_exps.weight"):
        return "experts_gate_up"
    if name.endswith("ffn_down_exps.weight"):
        return "experts_down"
    if name.startswith("blk.") and suffix in ATTN_FIVE and name.endswith(".weight"):
        return "attn"
    if name == "token_embd.weight":
        return "token_embd"
    if name == "output.weight":
        return "output"
    return "preserve"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inventory")
    ap.add_argument("--out-dir", default="results/unbound-v3")
    ap.add_argument("--expert-type", default="iq2_xs",
                    help="gate/up expert type (default iq2_xs)")
    ap.add_argument("--down-type", default="q2_0",
                    help="down expert type; must divide ne0 (default q2_0)")
    ap.add_argument("--max-gb", type=float, default=8.4)
    args = ap.parse_args()

    inv = json.load(open(args.inventory, encoding="utf-8"))
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    rules = []
    plan = []
    hist_counts = {}
    hist_bytes = {}
    total = 0
    problems = []

    for t in inv["tensors"]:
        src = TYPE_NAME.get(str(t["type"]))
        if src is None:
            src = _INV.tname(t["type"]).lower()
        cat = category(t["name"])
        if cat in ("experts_gate_up",):
            dst = args.expert_type
        elif cat == "experts_down":
            dst = args.down_type
        elif cat == "attn":
            dst = "q8_0"
        elif cat in ("token_embd", "output"):
            dst = "iq4_xs"
        else:
            dst = src
        if dst not in TYPE_SPEC:
            problems.append(f"{t['name']}: unknown target type {dst}")
            continue
        if dst not in ENGINE_SUPPORTED:
            problems.append(f"{t['name']}: target {dst} is not in ENGINE_SUPPORTED")
        try:
            b = tensor_bytes(t, dst)
        except ValueError as e:
            problems.append(str(e))
            continue
        total += (b + 31) // 32 * 32
        hist_counts[dst] = hist_counts.get(dst, 0) + 1
        hist_bytes[dst] = hist_bytes.get(dst, 0) + b
        plan.append({"name": t["name"], "dims": t["dims"], "category": cat,
                     "source_type": src, "target_type": dst, "bytes": b})
        rules.append(f"^{re.escape(t['name'])}$={dst}")

    if problems:
        for p in problems:
            print("ERROR", p, file=sys.stderr)
        sys.exit(1)

    rules_path = os.path.join(out_dir, "unbound-v3-tensor-types.txt")
    with open(rules_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(rules) + "\n")

    plan_path = os.path.join(out_dir, "unbound-v3-quant-plan.json")
    # gguf header + metadata + tensor-info table = data_start bytes. The output
    # header is the same size within a few bytes (--override-kv changes a name).
    header = inv["data_start"]
    projected = total + header
    out = {
        "source": inv["path"], "source_size": inv["size"],
        "n_tensors": len(plan), "rules": rules_path,
        "policy": {"attn": "q8_0", "experts_gate_up": args.expert_type,
                   "experts_down": args.down_type,
                   "token_embd/output": "iq4_xs", "other": "source type"},
        "histogram": {k: {"tensors": hist_counts[k], "bytes": hist_bytes[k]}
                      for k in sorted(hist_bytes, key=lambda x: -hist_bytes[x])},
        "payload_bytes": total,
        "header_bytes_estimate": header,
        "projected_file_bytes": projected,
        "projected_file_gb": projected / 1e9,
        "fits_max_gb": projected / 1e9 <= args.max_gb,
        "tensors": plan,
    }
    json.dump(out, open(plan_path, "w", encoding="utf-8"), indent=1)

    print(f"source            {inv['path']}")
    print(f"tensors           {len(plan)}  (rules {len(rules)})")
    print(f"rules             {rules_path}")
    print(f"plan              {plan_path}")
    print(f"payload           {total:,} bytes ({total/1e9:.4f} GB)")
    print(f"header estimate   {header:,} bytes")
    print(f"projected file    {projected:,} bytes ({projected/1e9:.4f} GB, {projected/2**30:.4f} GiB)")
    print(f"fits {args.max_gb} GB     {out['fits_max_gb']}")
    print("histogram:")
    for k in sorted(hist_bytes, key=lambda x: -hist_bytes[x]):
        print(f"  {k:8s} {hist_counts[k]:4d} tensors {hist_bytes[k]:14,} bytes "
              f"({hist_bytes[k]/1e9:7.4f} GB)")
    if not out["fits_max_gb"]:
        print("PROJECTED SIZE EXCEEDS THE LIMIT", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
