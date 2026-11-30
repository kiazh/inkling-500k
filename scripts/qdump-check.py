"""Independent check of a QDMP1 reference-query dump + its Sigma_q.

Pure stdlib: the point is to recompute, on the host, the same numbers the fit
prints, so a layout error (wrong stride, wrong head) cannot pass unnoticed.

  1. per-visit RMS of the dumped queries (zeros / garbage / wrong stride show up)
  2. Sigma_q[kv] = (1/nq) sum q q^T over the three query heads of the KV head,
     uncentred, from all visits of the requested layer: trace, diagonal spread,
     and a Jacobi eigendecomposition for the top-10 share and condition number.
  3. optional holdout: Sigma_q from even vs odd tokens; reports the relative
     Frobenius change and the cosine of the two whitening operators.

Usage: python scripts/qdump-check.py <dump.bin> <layer> [--eig] [--holdout]
"""
import struct
import sys


def load(path):
    b = open(path, "rb").read()
    assert b[:8] == b"QDMP1\0\0\0", "not a QDMP1 dump"
    n_slots, nh, hd, n_tok = struct.unpack_from("<4I", b, 8)
    layers = list(struct.unpack_from(f"<{n_slots}I", b, 24))
    off = 24 + 4 * n_slots
    n_float = n_tok * n_slots * nh * hd
    data = struct.unpack_from(f"<{n_float}f", b, off)
    return n_slots, nh, hd, n_tok, layers, data


def sigma(data, n_slots, nh, hd, n_tok, slots, kv, pick=None):
    n = 128 * 128
    s = [0.0] * n
    nq = 0
    rec = n_slots * nh * hd
    for t in range(n_tok):
        if pick is not None and (t % 2) != pick:
            continue
        base = t * rec
        for sl in slots:
            for j in range(3):
                h = kv * 3 + j
                q = data[base + sl * nh * hd + h * hd: base + sl * nh * hd + (h + 1) * hd]
                for a in range(128):
                    qa = q[a]
                    if qa == 0.0:
                        continue
                    row = a * 128
                    for bb in range(a, 128):
                        s[row + bb] += qa * q[bb]
            nq += 3
    inv = 1.0 / max(nq, 1)
    for a in range(128):
        for bb in range(a, 128):
            v = s[a * 128 + bb] * inv
            s[a * 128 + bb] = v
            s[bb * 128 + a] = v
    return s, nq


def jacobi(a, n=128, sweeps=24):
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = sum(a[p][q] ** 2 for p in range(n) for q in range(p + 1, n))
        if off < 1e-24:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1e-30:
                    continue
                theta = 0.5 * (a[q][q] - a[p][p]) / apq
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + (theta * theta + 1.0) ** 0.5)
                c = 1.0 / (t * t + 1.0) ** 0.5
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    return [a[i][i] for i in range(n)], v


def main():
    path, layer = sys.argv[1], int(sys.argv[2])
    want_eig = "--eig" in sys.argv
    want_hold = "--holdout" in sys.argv
    n_slots, nh, hd, n_tok, layers, data = load(path)
    print(f"dump {path}: {n_slots} slots x {nh} heads x {hd}, {n_tok} tokens, layers {layers}")
    rec = n_slots * nh * hd
    for sl in range(n_slots):
        acc = 0.0
        cnt = 0
        for t in range(min(n_tok, 64)):
            b0 = t * rec + sl * nh * hd
            for i in range(nh * hd):
                x = data[b0 + i]
                acc += x * x
                cnt += 1
        print(f"  slot {sl} layer {layers[sl]:2d}: rms {((acc / max(cnt, 1)) ** 0.5):.4f}")
    slots = [i for i, l in enumerate(layers) if l == layer]
    if not slots:
        print(f"layer {layer} not in this dump")
        return
    print(f"layer {layer}: slots {slots}, {n_tok} tokens x {len(slots)} visits x 3 heads = {3 * len(slots) * n_tok} rows/kv")
    for kv in range(8):
        s, nq = sigma(data, n_slots, nh, hd, n_tok, slots, kv)
        diag = [s[i * 128 + i] for i in range(128)]
        tr = sum(diag)
        print(f"  kv{kv}: nq {nq} trace {tr:.4e} diag {max(diag):.3e}..{min(diag):.3e} ratio {max(diag) / max(min(diag), 1e-30):.2f}")
        if want_eig and kv == 0:
            m = [row[:] for row in (s[i * 128:(i + 1) * 128] for i in range(128))]
            vals, _ = jacobi(m)
            vals.sort(reverse=True)
            tr2 = sum(vals)
            print(f"    eig trace {tr2:.4e} lmax {vals[0]:.4e} lmin {vals[-1]:.4e} "
                  f"cond {vals[0] / max(vals[-1], 1e-30):.1f} top10 {100.0 * sum(vals[:10]) / tr2:.1f}%")
            print("    eig[0:8] " + " ".join(f"{v:.3e}" for v in vals[:8]))
        if want_hold and kv == 0:
            s0, n0 = sigma(data, n_slots, nh, hd, n_tok, slots, kv, pick=0)
            s1, n1 = sigma(data, n_slots, nh, hd, n_tok, slots, kv, pick=1)
            d0 = [s0[i * 128 + i] for i in range(128)]
            d1 = [s1[i * 128 + i] for i in range(128)]
            num = sum((a - b) ** 2 for a, b in zip(d0, d1))
            den = sum(a * a for a in d0)
            c = sum(a * b for a, b in zip(d0, d1)) / max((den * sum(b * b for b in d1)) ** 0.5, 1e-30)
            print(f"    holdout (even {n0} vs odd {n1} rows): diagonal rel-Frobenius {100.0 * (num / max(den, 1e-30)) ** 0.5:.2f}%, diag cosine {c:.6f}")


if __name__ == "__main__":
    main()
