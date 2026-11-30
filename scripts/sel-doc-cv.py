"""Leave-one-token-out check of the document-regime Sigma_q.

The 4.13% doc-query result was fitted on the 128-token doc dump that contains
the audit token.  This computes, for every doc token, the whitening mismatch
q_t^T Sigma_{-t}^-1 q_t with token t held out.  If token 0 is typical, the
strict-holdout error should match the in-sample story; if the LOO proxies are
all much larger, the metric's apparent 4.13% was self-fit.

CPU only.
"""
import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("smf", "scripts/sel-mixture-fit.py")
smf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smf)

DUMP = "results/raw/sel-fit/qdump-128k-l5.bin"
LAYER = 5


def main():
    dump = smf.load(DUMP)
    n = dump["n_tok"]
    slots = [i for i, l in enumerate(dump["layers"]) if l == LAYER]
    arr = dump["arr"][:, slots]                     # (n, ns, 24, 128)
    Q = np.stack([
        arr[:, :, kv * 3:(kv + 1) * 3, :].reshape(n, -1, 128).astype(np.float64)
        for kv in range(8)
    ])                                              # (8, n, 3, 128)
    flat = Q.reshape(8, n * 3, 128)
    total = np.einsum("kni,knj->kij", flat, flat)   # (8,128,128) unnormalised
    prox = np.zeros((n, 8))
    for t in range(n):
        for kv in range(8):
            sub = Q[kv, t].T @ Q[kv, t]
            S = (total[kv] - sub) / ((n - 1) * 3)
            # mean over the three query heads of this KV head
            vals = []
            for j in range(3):
                q = Q[kv, t, j]
                Si, _ = smf.clip_metric(S)
                vals.append(float(q @ np.linalg.solve(Si, q)))
            prox[t, kv] = np.mean(vals)
    m = prox.mean(axis=1)
    s = np.sort(m)
    t0 = m[0]
    print(f"doc LOO whitening mismatch over {n} tokens (matched expectation 128):")
    print(f"  mean {m.mean():.1f}  median {np.median(m):.1f}  p95 {np.percentile(m,95):.1f}  max {m.max():.1f}")
    print(f"  token 0: {t0:.1f}  rank {int((m < t0).sum())+1}/{n}  percentile {100.0*(m < t0).mean():.1f}%")
    print(f"  tokens below 160: {int((m < 160).sum())}/{n}; below 200: {int((m < 200).sum())}/{n}")

    # even/odd split stability
    S0 = np.empty((8, 128, 128)); S1 = np.empty_like(S0)
    for kv in range(8):
        q0 = Q[kv, 0::2].reshape(-1, 128)
        q1 = Q[kv, 1::2].reshape(-1, 128)
        S0[kv] = q0.T @ q0 / len(q0)
        S1[kv] = q1.T @ q1 / len(q1)
    hs = [smf.hs_overlap(S0[kv], S1[kv]) for kv in range(8)]
    print(f"  even/odd HS mean {np.mean(hs):.4f} range {np.min(hs):.4f}-{np.max(hs):.4f}")


if __name__ == "__main__":
    main()
