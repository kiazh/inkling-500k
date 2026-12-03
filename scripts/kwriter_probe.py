"""K-writer probe: can a learned basis make 2-bit K match q4 K?

K' = K R^T, q' = q R^T (R orthogonal) leaves q.k exact, then K' is quantized
block-32. Centering K is free: q.(k-mu) differs from q.k by a per-query
constant, which softmax cancels. Metric is the V-probe's output relative error
with V exact, so it isolates the K term.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from oscar_probe import (load_dump, attn_pass, weights, q_blk32, wht_R,  # noqa: E402
                         pca_R, oscar_R, metrics, summarize, NKV, NQ)

DUMP = ROOT / "results" / "raw" / "kv16-16k" / "dump"
OUT = ROOT / "results" / "raw" / "kwriter"


def qarm(d, R, bits, center):
    """Quantize K in basis R, run attention with q in the same basis, V exact."""
    K = d["K"]
    Q = d["Q"]
    Khat = np.empty_like(K)
    for h in range(NKV):
        Kh = K[h] - K[h].mean(0) if center else K[h]
        Kr = Kh @ R.T
        Khat[h] = q_blk32(Kr, bits)
    Qr = Q @ R.T
    return attn_pass(d, Khat, d["V"], Qr)


def qwpca_R(Kh, s):
    """PCA of K weighted by per-key importance s (attention mass)."""
    mu = Kh.mean(0)
    Kc = (Kh - mu) * np.sqrt(np.maximum(s, 0.0))[:, None]
    C = Kc.T @ Kc / max(Kc.shape[0], 1)
    lam, U = np.linalg.eigh(0.5 * (C + C.T))
    return U.T, lam


def main() -> None:
    d = load_dump(str(DUMP))
    dense = attn_pass(d, d["K"], d["V"], d["Q"])
    W = weights(d)
    imp = W.sum(axis=(0, 1))  # per key, summed over tokens and query heads
    imp = imp / max(imp.mean(), 1e-9)
    rows = []

    def run(name, R, bits, center):
        out = qarm(d, R, bits, center)
        s = summarize(metrics(out, dense))
        rows.append(dict(arm=name, bits=bits, **s))
        print(f"{name:22s} bits={bits} mean {s['mean']*100:6.3f}%  "
              f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}")

    I = np.eye(NQ)
    run("K q4 native", I, 4, False)
    run("K q4 WHT", wht_R(1), 4, True)
    run("K 2bit native", I, 2, False)
    for seed in (1, 2, 3):
        run(f"K 2bit WHT s{seed}", wht_R(seed), 2, True)
    for h in (0,):
        pass
    # PCA / OSCAR / weighted PCA are per KV head; build per-head rotations.
    for name, bits in (("K 2bit PCA", 2), ("K 2bit OSCAR", 2),
                       ("K 2bit qwPCA", 2), ("K 3bit qwPCA", 3)):
        Khat = np.empty_like(d["K"])
        Qr = np.empty_like(d["Q"])
        for h in range(NKV):
            Kh = d["K"][h]
            Qh = d["Q"][:, h * 3:h * 3 + 3, :].reshape(-1, NQ)
            if name.endswith("PCA"):
                R, _ = pca_R(Kh)
            elif name.endswith("OSCAR"):
                R, _ = oscar_R(Qh, Kh, center_k=True)
            else:
                R, _ = qwpca_R(Kh, imp)
            Kr = (Kh - Kh.mean(0)) @ R.T
            Khat[h] = q_blk32(Kr, bits)
            Qr[:, h * 3:h * 3 + 3, :] = Qh.reshape(-1, 3, NQ) @ R.T
        out = attn_pass(d, Khat, d["V"], Qr)
        s = summarize(metrics(out, dense))
        rows.append(dict(arm=name, bits=bits, **s))
        print(f"{name:22s} bits={bits} mean {s['mean']*100:6.3f}%  "
              f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kwriter_basis.json").write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {OUT / 'kwriter_basis.json'}")


if __name__ == "__main__":
    main()
