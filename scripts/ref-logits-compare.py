"""Compare the FA and non-FA reference dumps and assert the sanity gates.

Usage: python scripts/ref-logits-compare.py [results/ref-logits]

Writes fa-vs-nofa.txt and prints PASS/FAIL for the dump's sanity properties.
Pure stdlib: no numpy on this box.
"""

import hashlib
import heapq
import math
import os
import struct
import sys

SOFTCAP = 30.0
N_VOCAB = 200058


def load_f32(path):
    raw = open(path, "rb").read()
    if len(raw) % 4:
        raise SystemExit(f"{path}: size {len(raw)} is not a multiple of 4")
    return struct.unpack(f"<{len(raw) // 4}f", raw), raw


def top_k(vals, k):
    return heapq.nlargest(k, range(len(vals)), key=lambda i: vals[i])


def check_vector(name, vals, failures):
    finite = [v for v in vals if math.isfinite(v)]
    if len(finite) != len(vals):
        failures.append(f"{name}: {len(vals) - len(finite)} non-finite logits")
    lo, hi = min(finite), max(finite)
    if hi > SOFTCAP or lo < -SOFTCAP:
        failures.append(f"{name}: range [{lo:.4f}, {hi:.4f}] exceeds softcap {SOFTCAP}")
    top = top_k(vals, 32)
    if len(set(top)) != 32:
        failures.append(f"{name}: top-32 has duplicate ids")
    return lo, hi, top


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "results/ref-logits"
    fa, raw_fa = load_f32(os.path.join(base, "llama-b12810-cpu-fa.logits.f32"))
    nofa, raw_nofa = load_f32(os.path.join(base, "llama-b12810-cpu-nofa.logits.f32"))
    failures = []

    if len(fa) != N_VOCAB or len(nofa) != N_VOCAB:
        failures.append(f"n_vocab {len(fa)}/{len(nofa)}, expected {N_VOCAB}")

    for name, vals in (("fa", fa), ("nofa", nofa)):
        lo, hi, top = check_vector(name, vals, failures)
        print(f"{name}: min {lo:.6f} max {hi:.6f} argmax {top[0]} "
              f"({vals[top[0]]:.6f}) top32 logit span {vals[top[0]]:.4f}..{vals[top[-1]]:.4f}")

    diffs = [abs(x - y) for x, y in zip(fa, nofa)]
    max_d = max(diffs)
    mean_d = sum(diffs) / len(diffs)
    na = math.sqrt(sum(x * x for x in fa))
    nb = math.sqrt(sum(x * x for x in nofa))
    cos = sum(x * y for x, y in zip(fa, nofa)) / (na * nb)
    ta, tb = top_k(fa, 32), top_k(nofa, 32)
    overlap = len(set(ta) & set(tb))

    lines = [
        "llama.cpp b12810 CPU, 512-token prefix, logits at position 511 (predicts token 512)",
        "",
        "flash-attn auto (stock default) vs flash-attn off, same weights, same ids, same threads",
        "",
        f"max_abs_diff   {max_d:.6f}",
        f"mean_abs_diff  {mean_d:.6f}",
        f"cosine         {cos:.9f}",
        f"top32_overlap  {overlap} of 32",
        f"fa   top8 ids: {ta[:8]}",
        f"nofa top8 ids: {tb[:8]}",
        f"n_vocab {len(fa)}",
        "",
        "Read this as the reference floor: two llama.cpp CPU kernels for the same model differ by this much.",
        "An engine that matches one of them to cos 0.999 is not broken; it is on the other attention path.",
    ]
    out = os.path.join(base, "fa-vs-nofa.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print()
    print("\n".join(lines))
    print()
    print(f"sha256 fa   {hashlib.sha256(raw_fa).hexdigest()}")
    print(f"sha256 nofa {hashlib.sha256(raw_nofa).hexdigest()}")
    print()
    if failures:
        for f in failures:
            print("FAIL", f)
        raise SystemExit(1)
    print("PASS: finite, inside softcap, top-32 distinct")


if __name__ == "__main__":
    main()
