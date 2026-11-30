"""LOO mismatch of the doc metric shrunk toward the answer metric.

The pure doc metric is noisy (381 rows); the alpha mixture is a shrinkage
estimator.  This computes, for every doc token, the leave-one-out whitening
mismatch of alpha*Sigma_doc(-t) + (1-alpha)*Sigma_ans.  CPU only.
"""
import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("smf", "scripts/sel-mixture-fit.py")
smf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smf)

DOC = "results/raw/sel-fit/qdump-128k-l5.bin"
ANS = "results/raw/sel-fit/qdump-500k-c30.bin"
LAYER = 5
AUDIT_ANS = {1500, 3000, 4000}


def main():
    doc = smf.load(DOC)
    ans = smf.load(ANS)
    Sa, _ = smf.sigma(ans, LAYER, AUDIT_ANS)
    n = doc["n_tok"]
    slots = [i for i, l in enumerate(doc["layers"]) if l == LAYER]
    arr = doc["arr"][:, slots]
    Q = np.stack([
        arr[:, :, kv * 3:(kv + 1) * 3, :].reshape(n, -1, 128).astype(np.float64)
        for kv in range(8)
    ])
    flat = Q.reshape(8, n * 3, 128)
    total = np.einsum("kni,knj->kij", flat, flat)
    for alpha in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
        prox = np.zeros(n)
        for t in range(n):
            for kv in range(8):
                sub = Q[kv, t].T @ Q[kv, t]
                Sd = (total[kv] - sub) / ((n - 1) * 3)
                S = alpha * Sd + (1.0 - alpha) * Sa[kv]
                prox[t] += np.mean([
                    float(Q[kv, t, j] @ np.linalg.solve(smf.clip_metric(S)[0], Q[kv, t, j]))
                    for j in range(3)
                ]) / 8
        print(f"alpha {alpha:.1f}: doc LOO proxy mean {prox.mean():.1f} "
              f"median {np.median(prox):.1f} p95 {np.percentile(prox,95):.1f} "
              f"token0 {prox[0]:.1f} rank {int((prox < prox[0]).sum())+1}/{n}")


if __name__ == "__main__":
    main()
