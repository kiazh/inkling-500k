"""Compare tensor-format allocation across GGUF censuses produced by ora-gguf-inspect.py.

Answers three questions in one pass:
  1. per-class bytes / bpw / MB-per-token table for each file, side by side
  2. exactly which tensors changed format between a baseline and a candidate
  3. the per-layer format map, so an allocation policy can be read off directly

Usage:
    python scripts/ora-compare.py baseline.json candA.json [candB.json ...]
"""

import argparse
import collections
import json

# Weights-per-block / bytes-per-block, keyed by the names we print.
BPB = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q6_K": (256, 210),
    "Q5_K": (256, 176), "Q4_K": (256, 144), "Q3_K": (256, 110), "Q2_K": (256, 84),
    "IQ1_S": (256, 50), "IQ1_M": (256, 56), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74),
    "IQ2_S": (256, 82), "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ4_XS": (256, 136),
    "IQ4_NL": (32, 18), "Q2_0": (64, 18), "NVFP4": (64, 36), "MXFP4": (32, 17),
    "TQ1_0": (256, 54), "TQ2_0": (256, 66),
}


def bits(name):
    w, b = BPB[name]
    return 8 * b / w


CLASSES = ["attn.q", "attn.k", "attn.v", "attn.output", "attn.gate", "control",
           "dense_ffn", "experts.gate_up", "experts.down", "head", "embed", "norm",
           "other"]


def load(p):
    d = json.load(open(p, encoding="utf-8"))
    t = {x["name"]: x for x in d["tensors"]}
    return d, t


def class_rows(d):
    c = d["census"]
    tot = d["totals"]["active_bytes"]
    rows = {}
    for k in CLASSES:
        if k not in c:
            continue
        v = c[k]
        rows[k] = (v["params"], v["store_bytes"],
                   8 * v["store_bytes"] / v["params"] if v["params"] else 0,
                   v["active_bytes"], (100 * v["active_bytes"] / tot) if tot else 0)
    return rows


def cat_of(name):
    if name == "output.weight":
        return "head"
    if name.startswith("token_embd"):
        return "embed"
    if "exps" in name:
        for k in ("gate_up_exps", "down_exps", "gate_exps", "up_exps"):
            if k in name:
                return "experts." + ("gate_up" if k == "gate_up_exps"
                                     else k.replace("_exps", ""))
        return "experts.other"
    for k in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate",
              "attn_q_norm", "attn_k_norm"):
        if k in name:
            return "attn." + k.replace("attn_", "")
    if "loop" in name or "control" in name:
        return "control"
    if ".ffn_" in name:
        return "dense_ffn"
    if "norm" in name:
        return "norm"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()

    docs, tabs = [], []
    for p in args.files:
        d, t = load(p)
        docs.append(d)
        tabs.append(t)

    names = [p.split("/")[-1].replace(".json", "") for p in args.files]
    print("files: " + ", ".join(f"{n} ({d['totals']['store_bytes']/1e9:.3f} GB, "
                                f"{d['totals']['file_bpw']:.3f} bpw, active "
                                f"{d['totals']['active_bytes']/1e9:.3f} GB)"
                                for n, d in zip(names, docs)))
    print()

    rows = [class_rows(d) for d in docs]
    keys = [k for k in CLASSES if any(k in r for r in rows)]
    w = 30
    print("per-class bytes and bits/weight")
    print(f"{'class':15s} " + " ".join(f"{n:>{w}s}" for n in names))
    for k in keys:
        cells = []
        for r in rows:
            if k in r:
                p, b, bpw, act, sh = r[k]
                cells.append(f"{b/2**20:7.0f}MB {bpw:5.2f}b {act/2**20:6.0f}/tok")
            else:
                cells.append(f"{'-':>{w}s}")
        print(f"{k:15s} " + " ".join(cells))
    tot = [d["totals"] for d in docs]
    print(f"{'TOTAL':15s} " + " ".join(
        f"{t['store_bytes']/2**20:7.0f}MB {t['file_bpw']:5.2f}b "
        f"{t['active_bytes']/2**20:6.0f}/tok" for t in tot))
    print()

    # per-class bpw delta vs baseline
    print("bpw delta vs baseline (positive = more bits)")
    print(f"{'class':15s} " + " ".join(f"{n:>10s}" for n in names[1:]))
    for k in keys:
        base = rows[0].get(k)
        if not base:
            continue
        cells = []
        for r in rows[1:]:
            cells.append(f"{r[k][2]-base[2]:+10.2f}" if k in r else f"{'-':>10s}")
        print(f"{k:15s} " + " ".join(cells))
    print()

    # exact tensor-format changes
    base = tabs[0]
    for name, tab in zip(names[1:], tabs[1:]):
        print(f"=== format changes: {names[0]} -> {name} ===")
        bypair = collections.Counter()
        changed = []
        for tn, t in base.items():
            if tn not in tab:
                changed.append((tn, t["type_name"], "DROPPED"))
                continue
            u = tab[tn]
            if u["type_name"] != t["type_name"]:
                bypair[(t["type_name"], u["type_name"])] += 1
                changed.append((tn, t["type_name"], u["type_name"]))
        for tn, u in tab.items():
            if tn not in base:
                changed.append((tn, "NEW", u["type_name"]))
        for (a, b), n in bypair.most_common():
            print(f"  {a:9s} -> {b:9s}  {n:3d} tensors")
        if not changed:
            print("  (none)")
        for tn, a, b in changed[:400]:
            print(f"    {tn:44s} {a:9s} -> {b}")
        print(f"  ({len(changed)} tensor changes)")
        print()

    # per-layer expert format map
    for name, tab in zip(names, tabs):
        print(f"=== per-layer expert format: {name} ===")
        print(f"  {'blk':>3s} {'gate_up':>9s} {'down':>9s}  {'attn q/k/v/o/gate':>28s}")
        for l in range(24):
            gu = tab.get(f"blk.{l}.ffn_gate_up_exps.weight")
            dn = tab.get(f"blk.{l}.ffn_down_exps.weight")
            at = [tab.get(f"blk.{l}.attn_{k}.weight") for k in
                  ("q", "k", "v", "output", "gate")]
            print(f"  {l:3d} {gu['type_name'] if gu else '-':>9s} "
                  f"{dn['type_name'] if dn else '-':>9s}  "
                  f"{'/'.join((x['type_name'] if x else '-') for x in at):>28s}")
        print()


if __name__ == "__main__":
    main()
