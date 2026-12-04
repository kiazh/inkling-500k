"""The 97.26 B cell on the layer-5 dump: engine K9 K + V40 V, same metric as 6.402/8.143.

K  = K9C2 container (k9-q16d3-k9-s05.k9), decoded from its bytes, aligned to the dump (+14).
V  = V40 clean container (decv/v40clean-16k-l5.npz), decoded from its bytes.
Eval: Probe.err, odd 48 tokens x 24 heads = 1152 rows; q4 K = q_blk32(K_f16,4) (72 B).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kwriter_probe import Probe, NKV, pct, q_blk32  # noqa: E402
import decv_probe as dv  # noqa: E402

R = r"C:\Users\kiash\inkling-500k"


def decode_v40(path, nmax):
    z = np.load(path)
    out = []
    for h in range(NKV):
        lv = z[f"lv{h}"].astype(np.float32)
        b = z[f"b{h}"].astype(np.float32)
        A = z[f"A{h}"].astype(np.float32)
        # unpack the bit planes (same as decv_pack.unpack_planes)
        rows = z[f"rows{h}"]
        bits = dv.VBITS[h]
        code = np.zeros((rows.shape[0], 128), np.int32)
        for k in range(bits):
            bb = np.unpackbits(rows[:, k * 16:(k + 1) * 16], axis=1, bitorder="little")
            code |= bb.astype(np.int32) << k
        u = lv[np.arange(128)[None, :], code]
        out.append((b + u @ A.T).astype(np.float32))
    return out


def align_raw(pr, raw, h, shift, fill):
    n = pr.nmax
    out = np.empty((n, 128), np.float32)
    for j in range(n):
        if j == 0:
            out[j] = raw[0]
        elif j <= shift:
            out[j] = q_blk32(fill[j:j + 1].astype(np.float64), 4)[0]
        else:
            out[j] = raw[j - shift]
    return out


def main():
    t0 = time.time()
    pr = Probe(os.path.join(R, "results", "raw", "kv16-16k", "dump"))
    even = (np.arange(pr.nt) % 2) == 0
    odd = ~even
    Kb, Vb, maxk = dv.load_ckpt(os.path.join(R, "results", "raw", "prefill-chain",
                                             "kv48-q16d3-s05.bin"))
    shift, frac = dv.find_shift(pr, Kb, maxk)
    k9k, _ = dv.load_k9(os.path.join(R, "..", "inkling-500k-wt", "k9", "results", "raw",
                                     "k9-ckpt-u32-all", "k9-q16d3-k9-s05.k9"), pr.nmax)
    K9a = [align_raw(pr, k9k[h], h, shift, pr.K[h]) for h in range(NKV)]
    del k9k
    V40 = decode_v40(os.path.join(R, "results", "raw", "decv", "v40clean-16k-l5.npz"), pr.nmax)
    Kq72 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
    print(f"shift {shift} ({frac:.0%}) [{time.time()-t0:.0f}s]", flush=True)

    def show(tag, Kl, Vl, kb):
        e, c = pr.err(Kl, Vl)
        s = pct(e[odd].ravel())
        a = pct(e.ravel())
        print(f"  {tag:<46} odd {s['mean']:7.3f}%  p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  "
              f"worst {s['worst']:6.2f}  cos {np.mean(c[odd]):.6f} | all {a['mean']:6.3f}  "
              f"{kb:6.2f} B", flush=True)
        return s

    show("q4 K 72B + q4 V (control, 144 B)", Kq72,
         [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)], 144.0)
    s112 = show("q4 K 72B + V40 (112.06 B)", Kq72, V40, 112.063)
    s97 = show("K9 K 57.19 + V40 40.06 (97.26 B)", K9a, V40, 97.257)
    show("K9 K only (V exact)", K9a, None, 57.194)
    # per-head for the 97.26 cell
    e, _ = pr.err(K9a, V40)
    print("  per-head 97.26 odd: " + " ".join(f"{100*e[odd][:,3*h:3*h+3].mean():.2f}"
                                              for h in range(NKV)), flush=True)
    print(f"  gate mean<=6.179/21.20/41.74: 97.26 -> "
          f"{'PASS' if s97['mean'] <= 6.179 and s97['p99'] <= 21.20 and s97['worst'] <= 41.74 else 'FAIL'}"
          f"; 112.06 -> {'PASS' if s112['mean'] <= 6.179 and s112['p99'] <= 21.20 and s112['worst'] <= 41.74 else 'FAIL'}",
          flush=True)
    print(f"done [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()


