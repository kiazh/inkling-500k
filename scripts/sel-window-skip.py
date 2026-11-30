"""Emit skip lists for position-conditioned answer metrics.

A QDMP1 dump records question-prefill and answer forwards in order.  This maps
each token to (question, phase, answer position) and writes comma-separated
skip lists so the engine can fit on one position window only.

Usage: python scripts/sel-window-skip.py [--log L] [--dump D] [--out O]
"""
import argparse
import json
import re
import struct

AUDIT_DEFAULT = "1500,3000,4000"


def rows(log, n_tok):
    q, a = [], []
    for line in open(log, encoding="utf-8", errors="replace"):
        m = re.search(r"question prefill (\d+) tok", line)
        if m:
            q.append(int(m.group(1)))
        m = re.search(r"answer (\d+) tok", line)
        if m:
            a.append(int(m.group(1)))
    out = []
    t = 0
    for qi, (ql, al) in enumerate(zip(q, a)):
        for i in range(ql):
            out.append((t, qi + 1, "q", -1)); t += 1
        for i in range(al):
            out.append((t, qi + 1, "a", i)); t += 1
    return out[:n_tok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="results/raw/sel-fit/qdump-500k.log")
    ap.add_argument("--dump", default="results/raw/sel-fit/qdump-500k-c30.bin")
    ap.add_argument("--audit", default=AUDIT_DEFAULT)
    ap.add_argument("--out", default="results/raw/sel-fit/mixture/window-skip.json")
    args = ap.parse_args()
    audit = {int(x) for x in args.audit.split(",") if x.strip()}
    b = open(args.dump, "rb").read(24)
    n_tok = struct.unpack_from("<4I", b, 8)[3]
    rr = rows(args.log, n_tok)
    all_idx = set(range(n_tok))
    out = {}
    out["question"] = sorted(t for t, _, ph, _ in rr if ph == "q")
    for name, lo, hi in (("pos_0_79", 0, 79), ("pos_80_159", 80, 159),
                         ("pos_160_239", 160, 239), ("pos_240_319", 240, 999)):
        keep = {t for t, _, ph, p in rr if ph == "a" and lo <= p <= hi}
        out[name] = sorted(all_idx - (keep - audit))
        out[name + "_n"] = len(keep)
    out["late"] = sorted(all_idx - ({t for t, _, ph, p in rr if ph == "a" and p >= 160} - audit))
    out["early"] = sorted(all_idx - ({t for t, _, ph, p in rr if ph == "a" and p < 160} - audit))
    out["audit"] = sorted(audit)
    out["n_tok"] = n_tok
    path = args.out
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"wrote {path}")
    for k, v in out.items():
        if isinstance(v, list) and k not in ("audit", "question"):
            print(f"  {k}: {len(v)} skip indices")
        elif isinstance(v, list):
            print(f"  {k}: {len(v)} indices")


if __name__ == "__main__":
    main()
