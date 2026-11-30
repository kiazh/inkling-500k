"""Per-head own-selection error for each rate, then a byte-budget allocation."""
import os, sys, time, itertools
import numpy as np
from common import Dump, OUT, relerr, NQ, NKV, D, HEADS
from selector import PqSketch

CACHE = os.path.join(OUT, "sketch")
RATES = [(8, 2), (8, 4), (8, 6), (8, 8), (16, 6)]   # 2,4,6,8,12 B
EVAL_T = list(range(1, NQ, 2))
F = 0.04
LAM = 1.4


def load(d, kv, rate):
    nsplit, bits = rate
    z = np.load(os.path.join(CACHE, f"opq-{nsplit}x{bits}-kv{kv}.npz"))
    s = PqSketch(nsplit, bits); s.cent = z["cent"]
    return z["R"], s, z["codes"]


def main():
    d = Dump(); outs = np.load(os.path.join(OUT, "refs.npz"))["out"]
    wp = np.load(os.path.join(CACHE, "whiten.npz")); Wi = wp["Wi"]
    err = np.zeros((NKV, len(RATES)), np.float64)
    for ri, rate in enumerate(RATES):
        for kv in range(NKV):
            R, sk, codes = load(d, kv, rate)
            nsplit, dim = sk.nsplit, D // sk.nsplit
            acc = []
            for t in EVAL_T:
                n = int(d.valid[t]); k = max(1, int(np.ceil(F * n)))
                q = d.q[t].reshape(NKV, 3, D)
                S = (d.K[kv, :n] @ q[kv].T) * d.scale + d.bias[t][HEADS[kv]][:, d.idx[t, :n]].T
                m = S.max(0)
                W = np.exp(S - m); W /= W.sum(0)
                kbar = d.K[kv, :n].mean(0)
                sumv = d.V[kv, :n].sum(0)
                for j3 in range(3):
                    qt = R @ (Wi[kv] @ q[kv, j3])
                    lut = np.empty((nsplit, sk.k), np.float32)
                    for sp in range(nsplit):
                        lut[sp] = sk.cent[sp] @ qt[sp * dim:(sp + 1) * dim]
                    s = np.zeros(n, np.float32)
                    for sp in range(nsplit):
                        s += lut[sp][codes[:n, sp]]
                    s *= d.scale
                    U = np.argpartition(-s, k - 1)[:k]
                    w = W[U, j3]
                    num = w @ d.V[kv, U]
                    den = w.sum()
                    e = np.exp(d.scale * (q[kv, j3] @ kbar) + d.bias[t, kv * 3 + j3, 1024] - m[j3])
                    num = num + LAM * e * (sumv - d.V[kv, U].sum(0))
                    den = den + LAM * e * (n - k)
                    acc.append(relerr(num / den, outs[t, kv, j3]))
            err[kv, ri] = np.mean(acc)
            print(f"rate {rate[0]}x{rate[1]} ({rate[0]*rate[1]/8:.0f}B) kv{kv} "
                  f"err {err[kv,ri]*100:.3f}%", flush=True)
    np.savez(os.path.join(OUT, "own-errors.npz"), err=err,
             rates=np.array([r[0] * r[1] for r in RATES]))

    print("\nmatrix (kv x rate), %:")
    print("kv  " + "  ".join(f"{r[0]*r[1]/8:4.0f}B" for r in RATES))
    for kv in range(NKV):
        print(f"{kv}  " + "  ".join(f"{err[kv,ri]*100:5.2f}" for ri in range(len(RATES))))

    # brute-force allocation under budget (mean bytes <= budget)
    bytes_ = np.array([r[0] * r[1] / 8 for r in RATES])
    for budget in (4.0, 5.0, 6.0, 8.0):
        best = None
        for combo in itertools.product(range(len(RATES)), repeat=NKV):
            if bytes_[list(combo)].mean() > budget + 1e-9:
                continue
            score = err[np.arange(NKV), list(combo)].mean()
            if best is None or score < best[0]:
                best = (score, combo)
        print(f"budget {budget:.1f} B: mean own err {best[0]*100:.3f}%  "
              f"alloc {[f'{bytes_[i]:.0f}' for i in best[1]]}  "
              f"actual {bytes_[list(best[1])].mean():.2f} B")


if __name__ == "__main__":
    main()
