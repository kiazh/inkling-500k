"""Summarize a serve-500k run and evaluate the integration gate.

Usage: python scripts/serve-500k-report.py [run70]
Reads results/raw/serve-500k/<run>.jsonl, transcript.txt and run70-serve.txt.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw", "serve-500k")
TAG = sys.argv[1] if len(sys.argv) > 1 else "run70"


def main():
    jsonl = os.path.join(RAW, f"{TAG}.jsonl")
    if not os.path.exists(jsonl):
        raise SystemExit(f"missing {jsonl}")
    rows = [json.loads(l) for l in open(jsonl, encoding="utf-8") if l.strip()]
    print(f"{'q':12} {'qtok':>4} {'atok':>4} {'TTFT ms':>8} {'decode s':>9} {'tok/s':>7} "
          f"{'p50 ms':>7} {'p95 ms':>7} {'cold MB':>8} {'MB/tok':>7} {'hit':>7} {'evict':>6}")
    for r in rows:
        n = r["question_tokens"] + r["answer_tokens"] + 1
        print(f"{r['q']:12} {r['question_tokens']:4d} {r['answer_tokens']:4d} "
              f"{r['ttft_ms']:8.0f} {r['decode_s']:9.2f} {r['tok_s']:7.2f} "
              f"{r['p50_ms']:7.1f} {r['p95_ms']:7.1f} {r['cold_mb']:8.1f} "
              f"{r['cold_mb']/n:7.2f} "
              f"{r['hits']/max(1, r['hits']+r['misses'])*100:6.2f}% {r['evictions']:6d}")
    min_tps = min(r["tok_s"] for r in rows)
    max_cold = max(r["cold_mb"] / (r["question_tokens"] + r["answer_tokens"] + 1) for r in rows)
    dev = None
    log = os.path.join(RAW, f"{TAG}-serve.txt")
    if os.path.exists(log):
        txt = open(log, encoding="utf-8", errors="replace").read()
        m = re.search(r"device-local ~([0-9.]+) GB", txt)
        if m:
            dev = float(m.group(1))
        m = re.search(r"fast attention: ([^\n]+)", txt)
        if m:
            print("fast attention:", m.group(1).strip())
    print()
    print(f"min decode tok/s      {min_tps:.2f}   gate >=25   {'PASS' if min_tps >= 25 else 'FAIL'}")
    print(f"max cold MB/token     {max_cold:.2f}   gate <=25   {'PASS' if max_cold <= 25 else 'FAIL'}")
    if dev is not None:
        print(f"device-local GB       {dev:.2f}   gate <=9.5  {'PASS' if dev <= 9.5 else 'FAIL'}")
    print("coherence: read transcript.txt (2-3 answers required)")
    ref = os.path.join(RAW, "ref16k.f32")
    if os.path.exists(ref):
        import struct

        def rd(p):
            b = open(p, "rb").read()
            return struct.unpack("<%df" % (len(b) // 4), b)
        a = rd(ref)
        for name in ("check16k-slow.f32", "check16k-fast.f32"):
            p = os.path.join(RAW, name)
            if not os.path.exists(p):
                continue
            b = rd(p)
            n = min(len(a), len(b))
            dot = sum(a[i] * b[i] for i in range(n))
            na = sum(a[i] * a[i] for i in range(n)) ** 0.5
            nb = sum(b[i] * b[i] for i in range(n)) ** 0.5
            ma = max(abs(a[i] - b[i]) for i in range(n))
            top = sorted(range(n), key=lambda i: -b[i])[:5]
            print(f"{name} vs Intel ref16k: cos {dot/(na*nb):.9f} max_abs {ma:.3e} top5 {top}")


if __name__ == "__main__":
    main()
