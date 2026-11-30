"""How much of the answer-regime Sigma_q is contaminated by question tokens?

The 500K reference dump records question-prefill forwards as well as answer
forwards.  Question reading is a third regime; including it in the answer
metric is a measurable bias.  This script fits Sigma_q on answer-phase rows
only (audit tokens held out) and compares the whitening mismatch for the three
held-out answer queries with the all-row fit.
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
            rows.append((t, qi + 1, "question", i)); t += 1
        for i in range(al):
            rows.append((t, qi + 1, "answer", i)); t += 1
    return rows[:n_tok]


def sigma_rows(dump, keep):
    slots = [i for i, l in enumerate(dump["layers"]) if l == LAYER]
    x = dump["arr"][np.ix_(np.array(sorted(keep), dtype=np.int64), slots)]
    S = np.empty((8, 128, 128), dtype=np.float64)
    for kv in range(8):
        q = x[:, :, kv * 3:(kv + 1) * 3, :].reshape(-1, 128).astype(np.float64)
        S[kv] = (q.T @ q) / len(q)
    return S


def main():
    dump = smf.load(DUMP)
    rows = mapping(dump["n_tok"])
    qidx = {r[0] for r in rows if r[2] == "question"}
    aidx = {r[0] for r in rows if r[2] == "answer"}
    print(f"rows {len(rows)}, question {len(qidx)}, answer {len(aidx)}")
    fit_all = {t for t in range(dump["n_tok"]) if t not in AUDIT}
    fit_pure = {t for t in aidx if t not in AUDIT}
    Sall = sigma_rows(dump, fit_all)
    Spure = sigma_rows(dump, fit_pure)
    qs = smf.held_out_queries(dump, LAYER, sorted(AUDIT))
    print(f"{'token':>6} {'phase':>6} {'pos':>4} {'all_proxy':>10} {'pure_proxy':>11} {'HS':>7}")
    for t in sorted(AUDIT):
        r = rows[t]
        pa = np.mean([smf.mismatch(Sall[kv], qs[t][kv]).mean() for kv in range(8)])
        pp = np.mean([smf.mismatch(Spure[kv], qs[t][kv]).mean() for kv in range(8)])
        hs = np.mean([smf.hs_overlap(Sall[kv], Spure[kv]) for kv in range(8)])
        print(f"{t:6d} {r[2]:>6} {r[3]:4d} {pa:10.1f} {pp:11.1f} {hs:7.4f}")
    print(f"fit rows: all {len(fit_all)*3}, pure {len(fit_pure)*3}")
    print("question token indices (first 20):", sorted(qidx)[:20])


if __name__ == "__main__":
    main()
