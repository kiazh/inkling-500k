"""Leave-one-token-out check of the answer-regime Sigma_q.

Same statistic as sel-doc-cv.py, sampled over the 5,879 answer-phase rows in
the 500K dump.  The answer metric has ~19k query rows, so its LOO mismatch
should sit near the matched value (128); the doc metric with 381 rows does not.
CPU only.
"""
import importlib.util
import re

import numpy as np

spec = importlib.util.spec_from_file_location("smf", "scripts/sel-mixture-fit.py")
smf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smf)

LOG = "results/raw/sel-fit/qdump-500k.log"
DUMP = "results/raw/sel-fit/qdump-500k-c30.bin"
LAYER = 5
AUDIT = {1500, 3000, 4000}


def mapping(n_tok):
    q, a = [], []
    for line in open(LOG, encoding="utf-8", errors="replace"):
        m = re.search(r"question prefill (\d+) tok", line)
        if m:
            q.append(int(m.group(1)))
        m = re.search(r"answer (\d+) tok", line)
        if m:
            a.append(int(m.group(1)))
    rows = []
    t = 0
    for qi, (ql, al) in enumerate(zip(q, a)):
        for i in range(ql):
            rows.append((t, qi + 1, "q", i)); t += 1
        for i in range(al):
            rows.append((t, qi + 1, "a", i)); t += 1
    return rows[:n_tok]


def main():
    dump = smf.load(DUMP)
    rows = mapping(dump["n_tok"])
    ans = [t for t, _, ph, _ in rows if ph == "a"]
    slots = [i for i, l in enumerate(dump["layers"]) if l == LAYER]
    arr = dump["arr"][:, slots]
    n = dump["n_tok"]
    Q = np.stack([
        arr[:, :, kv * 3:(kv + 1) * 3, :].reshape(n, -1, 128).astype(np.float64)
        for kv in range(8)
    ])
    ans_q = Q[:, ans]                                   # (8, n_ans, 3, 128)
    flat = ans_q.reshape(8, len(ans) * 3, 128)
    total = np.einsum("kni,knj->kij", flat, flat)
    sample = sorted(set(ans[::25]) | AUDIT | {1000, 2000, 5000})
    sample = [t for t in sample if t not in AUDIT]
    prox = []
    for t in sample:
        vals = []
        for kv in range(8):
            sub = Q[kv, t].T @ Q[kv, t]
            S = (total[kv] - sub) / ((len(ans) - 1) * 3)
            vals.append(np.mean([float(Q[kv, t, j] @ np.linalg.solve(
                smf.clip_metric(S)[0], Q[kv, t, j])) for j in range(3)]))
        prox.append(np.mean(vals))
    prox = np.array(prox)
    print(f"answer LOO proxy over {len(sample)} tokens (matched 128):")
    print(f"  mean {prox.mean():.1f} median {np.median(prox):.1f} "
          f"p95 {np.percentile(prox,95):.1f} max {prox.max():.1f}")


if __name__ == "__main__":
    main()
