"""Is the answer-regime Sigma_q stable across questions and decode positions?

If the 20 questions share one operator (high HS), the regime is the right
abstraction.  If position buckets differ (low HS), the token position is a
legal per-visit signal the engine already has.  CPU only.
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
            rows.append((t, qi + 1, "q", -1)); t += 1
        for i in range(al):
            rows.append((t, qi + 1, "a", i)); t += 1
    return rows[:n_tok]


def sigma_rows(dump, keep):
    slots = [i for i, l in enumerate(dump["layers"]) if l == LAYER]
    x = dump["arr"][np.ix_(np.array(sorted(keep), dtype=np.int64), slots)]
    S = np.empty((8, 128, 128), dtype=np.float64)
    for kv in range(8):
        q = x[:, :, kv * 3:(kv + 1) * 3, :].reshape(-1, 128).astype(np.float64)
        S[kv] = (q.T @ q) / len(q)
    return S


def mean_hs(A, B):
    return float(np.mean([smf.hs_overlap(A[kv], B[kv]) for kv in range(8)]))


def main():
    dump = smf.load(DUMP)
    rows = mapping(dump["n_tok"])
    answer = {t for t, _, ph, _ in rows if ph == "a"}
    fit = answer - AUDIT
    Sg = sigma_rows(dump, fit)
    qs = smf.held_out_queries(dump, LAYER, sorted(AUDIT))

    print("per-question answer metric vs global (HS), and audit-token proxy under each:")
    perq = {}
    for qi in range(1, 21):
        keep = {t for t, q, ph, _ in rows if q == qi and ph == "a"} - AUDIT
        if len(keep) < 20:
            continue
        S = sigma_rows(dump, keep)
        perq[qi] = S
        hs = mean_hs(Sg, S)
        print(f"  q{qi:2d}: rows {len(keep)*3:5d} HS {hs:.4f}")

    print("\nposition buckets vs global (HS), and audit-token proxy under the bucket metric:")
    buckets = [(0, 39), (40, 79), (80, 119), (120, 159), (160, 199), (200, 239), (240, 279), (280, 319)]
    for lo, hi in buckets:
        keep = {t for t, q, ph, p in rows if ph == "a" and lo <= p <= hi} - AUDIT
        if len(keep) < 20:
            continue
        S = sigma_rows(dump, keep)
        hs = mean_hs(Sg, S)
        line = f"  pos {lo:3d}-{hi:3d}: rows {len(keep)*3:5d} HS {hs:.4f}"
        for t in sorted(AUDIT):
            pos = dict((tt, p) for tt, _, ph, p in rows if ph == "a")[t]
            if lo <= pos <= hi:
                vals = [smf.mismatch(S[kv], qs[t][kv]).mean() for kv in range(8)]
                line += f" | t{t} proxy {np.mean(vals):.0f}"
        print(line)

    # Pairwise question HS range
    qs_ = [(qi, S) for qi, S in perq.items()]
    hs = [mean_hs(A, B) for i, (_, A) in enumerate(qs_) for _, B in qs_[i + 1:]]
    print(f"\npairwise question HS: mean {np.mean(hs):.4f} min {np.min(hs):.4f} max {np.max(hs):.4f}")


if __name__ == "__main__":
    main()
