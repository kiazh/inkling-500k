"""Compare two --dump-step0 prefixes, step by step, on the raw logits.

CPU only, stdlib.  The SWA ring gate is `max_abs == 0` on every step of a
64-token 16K run; a reordered arm (if any) is gated at cos >= 0.99999.

Usage:
  python scripts/swa-ring-compare.py <prefixA> <prefixB> [steps] [--cos T]

The serve-500k dump writes <prefix>.stepN.{logits,raw,finaln,states}.f32; this
reads `raw` (the full logits, not the top-k capped copy).
"""
import math
import sys
from array import array


def load(path):
    a = array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    pa, pb = sys.argv[1], sys.argv[2]
    steps = 64
    cos_gate = 0.99999
    rest = sys.argv[3:]
    if rest and not rest[0].startswith("--"):
        steps = int(rest.pop(0))
    while rest:
        if rest[0] == "--cos":
            cos_gate = float(rest[1]); rest = rest[2:]
        else:
            raise SystemExit(f"unknown arg {rest[0]}")
    worst_abs = 0.0
    worst_cos = 1.0
    for s in range(steps):
        fa = f"{pa}.step{s}.raw.f32"
        fb = f"{pb}.step{s}.raw.f32"
        a, b = load(fa), load(fb)
        if len(a) != len(b):
            raise SystemExit(f"step {s}: length {len(a)} vs {len(b)}")
        md = 0.0
        dot = na = nb = 0.0
        for x, y in zip(a, b):
            if not (math.isfinite(x) and math.isfinite(y)):
                md = float("inf")
                break
            d = float(x) - float(y)
            if abs(d) > md:
                md = abs(d)
            dot += float(x) * float(y)
            na += float(x) * float(x)
            nb += float(y) * float(y)
        cos = dot / max(math.sqrt(na) * math.sqrt(nb), 1e-30)
        worst_abs = max(worst_abs, md)
        worst_cos = min(worst_cos, cos)
        print(f"step {s:3d}  max_abs {md:.3e}  cos {cos:.9f}")
    print(f"worst max_abs {worst_abs:.3e}  worst cos {worst_cos:.9f}")
    ok = worst_abs == 0.0 and worst_cos >= cos_gate
    print("PASS" if ok else "FAIL",
          f"(gate: max_abs == 0 and cos >= {cos_gate})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
