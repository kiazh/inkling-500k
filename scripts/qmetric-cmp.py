"""Compare two Sigma_q estimates: are they the same metric in a different scale,
or different operators? Pure stdlib, trace-normalised.

Usage: python scripts/qmetric-cmp.py <dumpA.bin> <layerA> <dumpB.bin> <layerB>
"""
import struct
import sys


def load(path, layer):
    b = open(path, "rb").read()
    n_slots, nh, hd, n_tok = struct.unpack_from("<4I", b, 8)
    layers = list(struct.unpack_from(f"<{n_slots}I", b, 24))
    off = 24 + 4 * n_slots
    data = struct.unpack_from(f"<{n_tok * n_slots * nh * hd}f", b, off)
    slots = [i for i, l in enumerate(layers) if l == layer]
    sig = [[0.0] * (128 * 128) for _ in range(8)]
    nq = 0
    rec = n_slots * nh * hd
    for t in range(n_tok):
        for s in slots:
            base = t * rec + s * nh * hd
            for kv in range(8):
                for j in range(3):
                    h = kv * 3 + j
                    q = data[base + h * hd: base + (h + 1) * hd]
                    sp = sig[kv]
                    for a in range(128):
                        qa = q[a]
                        if qa == 0.0:
                            continue
                        row = a * 128
                        for bb in range(a, 128):
                            sp[row + bb] += qa * q[bb]
            nq += 3
    for sp in sig:
        for a in range(128):
            for bb in range(a, 128):
                v = sp[a * 128 + bb] / nq
                sp[a * 128 + bb] = v
                sp[bb * 128 + a] = v
    return sig, nq, n_tok


def norm(sp):
    tr = sum(sp[i * 128 + i] for i in range(128))
    return [x / tr for x in sp]


def main():
    pa, la, pb, lb = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    A, na, ta = load(pa, la)
    B, nb, tb = load(pb, lb)
    print(f"A {pa} L{la}: {ta} tokens, {na} rows/kv")
    print(f"B {pb} L{lb}: {tb} tokens, {nb} rows/kv")
    for kv in range(8):
        a, b = norm(A[kv]), norm(B[kv])
        # normalised Hilbert-Schmidt inner product of two PSD metrics: 1 = same
        num = sum(a[i] * b[i] for i in range(128 * 128))
        da = sum(x * x for x in a) ** 0.5
        db = sum(x * x for x in b) ** 0.5
        print(f"  kv{kv}: trace-normalised <A,B>/(|A||B|) = {num / (da * db):.4f}")


if __name__ == "__main__":
    main()
