"""Map every QDMP1 token to (question, phase, position) from the run log.

The dump records one row per forward step, so the order is
  q1 prefill, q1 decode, q2 prefill, q2 decode, ...
The log's `question prefill N tok` and `answer N tok` lines give the lengths.
The sum is 6551 for the 500K dump whose header says 6549; the two-token
difference is the boundary the engine does not dump. We keep the prefix and
trim at the end, which is enough to exclude whole question regions.

Usage: python scripts/sel-qdump-map.py
"""
import re
import struct

LOG = "results/raw/sel-fit/qdump-500k.log"
DUMP = "results/raw/sel-fit/qdump-500k-c30.bin"


def lengths():
    q, a = [], []
    for line in open(LOG, encoding="utf-8", errors="replace"):
        m = re.search(r"question prefill (\d+) tok", line)
        if m:
            q.append(int(m.group(1)))
        m = re.search(r"answer (\d+) tok", line)
        if m:
            a.append(int(m.group(1)))
    return q, a


def main():
    b = open(DUMP, "rb").read(24)
    n_slots, nh, hd, n_tok = struct.unpack_from("<4I", b, 8)
    q, a = lengths()
    assert len(q) == len(a) == 20, (len(q), len(a))
    rows = []
    t = 0
    for qi, (ql, al) in enumerate(zip(q, a)):
        for i in range(ql):
            rows.append((t, qi + 1, "question", i)); t += 1
        for i in range(al):
            rows.append((t, qi + 1, "answer", i)); t += 1
    print(f"parsed {len(rows)} rows, dump {n_tok}; trimming {len(rows)-n_tok}")
    rows = rows[:n_tok]
    for tok in (1500, 3000, 4000):
        print(f"token {tok}: {rows[tok]}")
    # question-region token indices
    qidx = [r[0] for r in rows if r[2] == "question"]
    print(f"question rows {len(qidx)} ({100.0*len(qidx)/len(rows):.1f}%), "
          f"answer rows {len(rows)-len(qidx)}")
    print("first/last question rows", qidx[:5], qidx[-5:])
    # ranges per question
    for qi in (0, 1, 19):
        rr = [r for r in rows if r[1] == qi + 1]
        print(f"q{qi+1}: rows {rr[0][0]}..{rr[-1][0]} "
              f"(q {sum(1 for r in rr if r[2]=='question')}, a {sum(1 for r in rr if r[2]=='answer')})")


if __name__ == "__main__":
    main()
