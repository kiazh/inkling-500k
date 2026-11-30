"""Compare engine logits with the llama.cpp reference (pure python; no numpy).

Usage: python scripts/d1-cmp.py A.f32 B.f32 [...]
Each pair is compared in order; prints cos, max|d|, mean|d|, top-1 and top-32 overlap.
"""
import array
import math
import sys


def load(p):
    a = array.array("f")
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return a


def stats(name, a, b):
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    dot = 0.0
    na = 0.0
    nb = 0.0
    mx = 0.0
    sm = 0.0
    bad = 0
    for i in range(n):
        x = a[i]
        y = b[i]
        if not (math.isfinite(x) and math.isfinite(y)):
            bad += 1
            continue
        dot += x * y
        na += x * x
        nb += y * y
        d = abs(x - y)
        if d > mx:
            mx = d
        sm += d
    cos = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else float("nan")
    ia = max(range(n), key=lambda i: a[i])
    ib = max(range(n), key=lambda i: b[i])
    ta = set(sorted(range(n), key=lambda i: -a[i])[:32])
    tb = set(sorted(range(n), key=lambda i: -b[i])[:32])
    print(
        "%-20s cos=%.7f max_abs=%.4f mean_abs=%.6f top1=%d/%d top32=%d/32 nonfinite=%d"
        % (name, cos, mx, sm / n, ia, ib, len(ta & tb), bad)
    )


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__)
        return 1
    cache = {}
    for i in range(0, len(args) - 1, 2):
        pa, pb = args[i], args[i + 1]
        for p in (pa, pb):
            if p not in cache:
                cache[p] = load(p)
        stats("%s vs %s" % (pa.split("\\")[-1], pb.split("\\")[-1]), cache[pa], cache[pb])
    return 0


if __name__ == "__main__":
    sys.exit(main())
