"""D1 check: Pearson r, linear fit and top-k agreement between two logit dumps.

Usage: python scripts/d1-fit.py A.f32 B.f32
"""
import array
import math
import sys


def load(p):
    a = array.array("f")
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return a


def main(pa, pb):
    a = load(pa)
    b = load(pb)
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    sa = sb = saa = sbb = sab = 0.0
    for i in range(n):
        x = a[i]
        y = b[i]
        sa += x
        sb += y
        saa += x * x
        sbb += y * y
        sab += x * y
    ma = sa / n
    mb = sb / n
    va = saa / n - ma * ma
    vb = sbb / n - mb * mb
    cov = sab / n - ma * mb
    r = cov / math.sqrt(va * vb)
    slope = cov / vb
    inter = ma - slope * mb
    resid = 0.0
    for i in range(n):
        e = a[i] - (slope * b[i] + inter)
        resid += e * e
    print("n=%d  mean_a=%.4f mean_b=%.4f  sd_a=%.4f sd_b=%.4f" % (n, ma, mb, math.sqrt(va), math.sqrt(vb)))
    print("pearson r=%.6f   a = %.6f*b + %.4f   resid_rms=%.4f" % (r, slope, inter, math.sqrt(resid / n)))
    for k in (1, 8, 32, 128, 1024):
        ta = sorted(range(n), key=lambda i: -a[i])[:k]
        tb = sorted(range(n), key=lambda i: -b[i])[:k]
        print("  top-%-4d overlap %d/%d" % (k, len(set(ta) & set(tb)), k))
    for i in range(0, 12):
        print("   id %6d  a=%9.4f  b=%9.4f" % (i, a[i], b[i]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
