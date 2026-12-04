#!/usr/bin/env python3
"""Exactness scan of every F32 tensor in a GGUF.

Question: is the F32 storage real precision, or an upcast of a narrower
format? For each tensor we count elements that fail an F16 round-trip and
elements that fail a BF16 round-trip (round-to-nearest-even on the low 16
mantissa bits). A tensor that is 100% BF16-exact can be recoded to BF16 with
max_abs 0 and no exception stream.

Reads the file in 8 MB chunks; never maps or holds a whole tensor.

Usage:
  python scripts/lossless-f32-scan.py models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
      --json results/raw/lossless-2026/f32-bf16-scan.json
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_inventory as G  # noqa: E402

CHUNK = 8 << 20


def group_of(name):
    if "loop_msg_query" in name:
        return "loop_msg_query"
    if any(s in name for s in ("loop_q_ctrl", "loop_k_ctrl",
                               "loop_v_ctrl", "loop_ffn_ctrl")):
        return "loop_ctrl"
    if "ffn_gate_inp" in name:
        return "dense_router"
    if "ffn_post_conv" in name:
        return "dense_postconv"
    if "res_query" in name:
        return "res_query"
    if "exps.scale" in name:
        return "expert_scale"
    if "exp_probs_b" in name:
        return "expert_bias"
    if "norm" in name:
        return "norm"
    if any(s in name for s in ("attn_post_conv", "attn_rel_bias",
                               "attn_q_clip", "attn_k_conv", "attn_v_conv")):
        return "attn_misc"
    return "other"


def scan_tensor(f, data_start, t):
    f.seek(data_start + t["offset"])
    left = t["bytes"]
    ne = nb16 = nbf = 0
    while left > 0:
        b = f.read(min(CHUNK, left))
        if not b:
            break
        left -= len(b)
        a = np.frombuffer(b[: len(b) // 4 * 4], dtype="<u4")
        if len(a) == 0:
            continue
        v = a.view("<f4")
        nb16 += int((v.astype("<f2").astype("<f4").view("<u4") != a).sum())
        rnd = ((a >> 16) & 1) + 0x7FFF
        nbf += int((((a + rnd) >> 16) << 16 != a).sum())
        ne += len(a)
    return ne, nb16, nbf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--json")
    args = ap.parse_args()
    info = G.parse(args.gguf)
    groups = collections.defaultdict(
        lambda: {"tensors": 0, "bytes": 0, "elems": 0, "not_f16": 0,
                 "not_bf16": 0, "bad_tensors_bf16": 0})
    bad = []
    f = open(info["path"], "rb")
    for t in info["tensors"]:
        if t["type"] != 0:
            continue
        g = group_of(t["name"])
        ne, nb16, nbf = scan_tensor(f, info["data_start"], t)
        d = groups[g]
        d["tensors"] += 1
        d["bytes"] += t["bytes"]
        d["elems"] += ne
        d["not_f16"] += nb16
        d["not_bf16"] += nbf
        if nbf:
            d["bad_tensors_bf16"] += 1
            bad.append({"name": t["name"], "elems": ne,
                        "not_f16": nb16, "not_bf16": nbf})
    f.close()

    total = {"tensors": 0, "bytes": 0, "elems": 0, "not_f16": 0, "not_bf16": 0}
    print(f"{'group':18s} {'tens':>4s} {'MB':>9s} {'elems':>10s} "
          f"{'notF16':>8s} {'%':>8s} {'notBF16':>8s} {'%':>8s}")
    for g, d in sorted(groups.items(), key=lambda kv: -kv[1]["bytes"]):
        for k in total:
            total[k] += d[k]
        print(f"{g:18s} {d['tensors']:4d} {d['bytes']/1e6:9.4f} {d['elems']:10d} "
              f"{d['not_f16']:8d} {100*d['not_f16']/d['elems']:8.4f} "
              f"{d['not_bf16']:8d} {100*d['not_bf16']/d['elems']:8.4f}")
    print(f"{'TOTAL':18s} {total['tensors']:4d} {total['bytes']/1e6:9.4f} "
          f"{total['elems']:10d} {total['not_f16']:8d} "
          f"{100*total['not_f16']/total['elems']:8.4f} "
          f"{total['not_bf16']:8d} "
          f"{100*total['not_bf16']/total['elems']:8.4f}")
    print()
    for x in sorted(bad, key=lambda z: -z["not_bf16"])[:10]:
        print(f"  BF16 miss {x['not_bf16']:7d}/{x['elems']:7d}  {x['name']}")
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        json.dump({"gguf": args.gguf, "groups": groups, "total": total,
                   "bf16_bad_tensors": bad}, open(args.json, "w"), indent=1)
        print("\nwrote", args.json)


if __name__ == "__main__":
    main()
