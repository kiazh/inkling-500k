#!/usr/bin/env python3
"""Verify the Unbound v3 500K requant against its source GGUF and the plan.

Checks:
  1. tensor count, names, dims and offset order are identical to the source
  2. every target type matches work/unbound-v3-quant-plan.json exactly
  3. every type used is in the engine's kernel list
  4. metadata is identical except an explicit allow-list of keys that
     quantization is expected to change (general.name, general.file_type,
     general.quantization_version, quantize.imatrix.*)
  5. file size and GB/GiB totals; fit against --max-gb

Exit code 0 only if every check passes.

Usage:
  python scripts/unbound_v3_verify.py SOURCE.gguf OUTPUT.gguf \
      --plan work/unbound-v3-quant-plan.json --max-gb 8.4 --json work/verify.json
"""
import argparse
import importlib.util
import json
import os
import sys


def _load(name, file):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


INV = _load("gguf_inventory", "gguf_inventory.py")

ENGINE_SUPPORTED = {
    "F32", "BF16", "Q8_0", "Q6_K", "Q5_K", "Q4_K", "IQ4_XS",
    "IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "Q2_0", "NVFP4",
}
# quantize necessarily rewrites these; everything else must be byte-equal.
ALLOWED_METADATA_DIFFS = {
    "general.name", "general.file_type", "general.quantization_version",
}
ALLOWED_METADATA_PREFIXES = ("quantize.imatrix.",)


def type_name(t):
    return INV.tname(t["type"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("output")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--base", help="base 744-tensor GGUF for the compatibility check")
    ap.add_argument("--expect-tensors", type=int, default=None)
    ap.add_argument("--max-gb", type=float, default=8.4)
    ap.add_argument("--json")
    args = ap.parse_args()

    src = INV.parse(args.source, full_kv=True)
    out = INV.parse(args.output, full_kv=True)
    plan = json.load(open(args.plan, encoding="utf-8"))
    planned = {t["name"]: t["target_type"].lower() for t in plan["tensors"]}

    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ((" - " + detail) if detail else ""))
        return ok

    ok = True
    ok &= check("tensor count equals source", src["n_tensors"] == out["n_tensors"],
                f"{src['n_tensors']} vs {out['n_tensors']}")
    if args.expect_tensors is not None:
        ok &= check(f"tensor count is {args.expect_tensors}",
                    out["n_tensors"] == args.expect_tensors,
                    f"{out['n_tensors']}")
    sn = [t["name"] for t in sorted(src["tensors"], key=lambda x: x["order"])]
    on = [t["name"] for t in sorted(out["tensors"], key=lambda x: x["order"])]
    ok &= check("tensor names and order identical", sn == on,
                "order and names match" if sn == on else "first diff at "
                + str(next((i for i, (a, b) in enumerate(zip(sn, on)) if a != b), "length")))
    sd = {t["name"]: t["dims"] for t in src["tensors"]}
    od = {t["name"]: t["dims"] for t in out["tensors"]}
    bad_dims = [n for n in sd if n in od and sd[n] != od[n]]
    ok &= check("dims identical", not bad_dims, bad_dims[:5])

    base_info = None
    base_only = []
    if args.base:
        base_info = INV.parse(args.base)
        bn = {t["name"]: t for t in base_info["tensors"]}
        outside = [n for n in on if n not in bn]
        ok &= check("every output name exists in the base model", not outside,
                    f"{len(outside)} outside, e.g. {outside[:5]}")
        base_bad = [n for n in on if n in bn and bn[n]["dims"] != sd.get(n)]
        ok &= check("every output shape equals the base shape", not base_bad,
                    base_bad[:5])
        base_only = sorted(set(bn) - set(on))
        ok &= check("output-only names: none", not (set(on) - set(bn)))
        ok &= check("omitted base tensors are only ffn_*_exps.scale",
                    all(n.endswith("_exps.scale") for n in base_only),
                    f"{len(base_only)} omitted")
        print(f"INFO base {base_info['n_tensors']} tensors; output omits "
              f"{len(base_only)} base tensors")
        for n in base_only:
            print(f"  omitted: {n}")

    mism = []
    for t in out["tensors"]:
        want = planned.get(t["name"])
        got = type_name(t).lower()
        if want != got:
            mism.append(f"{t['name']}: plan {want} != file {got}")
    ok &= check("per-tensor types match plan", not mism, "; ".join(mism[:8]))

    types_used = sorted({type_name(t) for t in out["tensors"]})
    unsupported = [x for x in types_used if x not in ENGINE_SUPPORTED]
    ok &= check("all types in engine kernel list", not unsupported,
                f"used {types_used}")

    ka, kb = set(src["kv"]), set(out["kv"])
    only_a = ka - kb
    only_b = {k for k in kb - ka
              if not (k in ALLOWED_METADATA_DIFFS or k.startswith(ALLOWED_METADATA_PREFIXES))}
    ok &= check("metadata keys identical (allow-list ignored)", not only_a and not only_b,
                f"only-source {sorted(only_a)} only-output {sorted(only_b)}")
    changed = []
    for k in sorted(ka & kb):
        if k in ALLOWED_METADATA_DIFFS or k.startswith(ALLOWED_METADATA_PREFIXES):
            continue
        if src["kv"][k] != out["kv"][k]:
            changed.append(k)
    ok &= check("metadata values identical (allow-list ignored)", not changed, changed[:8])

    hist = {}
    for t in out["tensors"]:
        n = type_name(t)
        h = hist.setdefault(n, {"tensors": 0, "bytes": 0})
        h["tensors"] += 1
        h["bytes"] += t["bytes"]

    # Tensors whose plan type equals the source type must be copied, not
    # re-encoded. Prove it with SHA-256 over the payload bytes.
    preserved = [t["name"] for t in plan["tensors"]
                 if t["source_type"] == t["target_type"]]
    hs = INV.hash_tensor_data(src, preserved)
    ho = INV.hash_tensor_data(out, preserved)
    bad_hash = [n for n in preserved if hs[n] != ho[n]]
    ok &= check("preserved tensors byte-identical", not bad_hash,
                f"{len(preserved)} tensors, {len(bad_hash)} differ")

    gb = out["size"] / 1e9
    fits = gb <= args.max_gb
    ok &= check(f"size <= {args.max_gb} GB", fits,
                f"{out['size']:,} bytes = {gb:.4f} GB = {out['size']/2**30:.4f} GiB")

    print("\noutput histogram:")
    for k in sorted(hist, key=lambda x: -hist[x]["bytes"]):
        print(f"  {k:8s} {hist[k]['tensors']:4d} tensors {hist[k]['bytes']:14,} bytes "
              f"({hist[k]['bytes']/1e9:7.4f} GB)")

    result = {
        "source": args.source, "source_size": src["size"],
        "output": args.output, "output_size": out["size"],
        "output_gb": gb, "output_gib": out["size"] / 2**30,
        "max_gb": args.max_gb, "fits": fits,
        "n_tensors": out["n_tensors"], "types_used": types_used,
        "histogram": hist, "checks": checks, "ok": ok,
        "preserved_tensors": len(preserved),
        "preserved_hash_mismatches": bad_hash,
        "base": args.base,
        "base_n_tensors": base_info["n_tensors"] if base_info else None,
        "omitted_base_tensors": base_only,
        "metadata_changes": {k: {"source": src["kv"].get(k), "output": out["kv"].get(k)}
                             for k in sorted(ka | kb)
                             if src["kv"].get(k) != out["kv"].get(k)},
    }
    if args.json:
        json.dump(result, open(args.json, "w", encoding="utf-8"), indent=1)
        print(f"\nwrote {args.json}")
    print("\nRESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
