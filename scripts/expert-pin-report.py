"""Compare expert-pin runs from serve-500k --jsonl logs.

Usage:
  python scripts/expert-pin-report.py --base B.jsonl --new N.jsonl [--greedy G.jsonl] [--md]

Every JSONL line is one question:
  dec_forwards, dec_hits, dec_misses, dec_evictions, dec_cold_mb,
  p50_ms, p95_ms, tok_s, answer_ids, ...
"""
import argparse
import json
import statistics
import sys


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        raise SystemExit(f"{path}: empty")
    return rows


def agg(rows):
    fwd = sum(r.get("dec_forwards", r["answer_tokens"]) for r in rows)
    hit = sum(r["dec_hits"] for r in rows)
    miss = sum(r["dec_misses"] for r in rows)
    ev = sum(r.get("dec_evictions", r.get("evictions", 0)) for r in rows)
    cold = sum(r["dec_cold_mb"] for r in rows)
    p50 = [r["p50_ms"] for r in rows]
    p95 = [r["p95_ms"] for r in rows]
    return dict(
        questions=len(rows), forwards=fwd, hits=hit, misses=miss, evictions=ev,
        hit_pct=100.0 * hit / max(1, hit + miss),
        cold_mb=cold, cold_mb_tok=cold / max(1, fwd),
        p50_mean=statistics.mean(p50), p50_med=statistics.median(p50),
        p95_mean=statistics.mean(p95),
        ms_per_tok=1000.0 * sum(r["decode_s"] for r in rows) / max(1, fwd - len(rows)),
        tok_s=sum(r["answer_tokens"] for r in rows) / max(1e-9, sum(r["decode_s"] for r in rows)),
    )


def same_answers(a, b):
    n = min(len(a), len(b))
    eq = sum(1 for i in range(n) if a[i]["answer_ids"] == b[i]["answer_ids"])
    return eq, len(a), len(b)


def row(name, a):
    return (f"| {name} | {a['questions']} | {a['forwards']} | {a['hit_pct']:.2f}% | "
            f"{a['misses']/max(1,a['forwards']):.1f} | {a['cold_mb_tok']:.2f} | "
            f"{a['p50_med']:.1f} | {a['p95_mean']:.1f} | {a['tok_s']:.2f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--greedy")
    ap.add_argument("--bw-gbs", type=float, default=12.6, help="cold PCIe rate")
    ap.add_argument("--md", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()

    b, n = agg(load(args.base)), agg(load(args.new))
    g = agg(load(args.greedy)) if args.greedy else None
    eq, nb, nn = same_answers(load(args.base), load(args.new))
    saved_mb = b["cold_mb_tok"] - n["cold_mb_tok"]
    saved_ms = saved_mb * 1e6 / (args.bw_gbs * 1e9) * 1e3
    out = dict(base=b, new=n, greedy=g,
               answer_ids_equal=eq, answer_ids_compared=nb,
               cold_saved_mb_tok=saved_mb, cold_saved_ms=saved_ms,
               measured_p50_delta_ms=b["p50_med"] - n["p50_med"],
               gate_cold_20mb=n["cold_mb_tok"] <= 20.0,
               gate_2ms=(b["p50_med"] - n["p50_med"]) >= 2.0)
    print("| run | q | forwards | hit | misses/tok | cold MB/tok | p50 ms | p95 ms | tok/s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(row("base", b))
    print(row("new", n))
    if g:
        print(row("greedy", g))
    print(f"\nanswer ids identical (zero-KL check): {eq}/{nb} questions "
          f"({nn} in new)")
    print(f"cold saved: {saved_mb:.2f} MB/tok = {saved_ms:.2f} ms at {args.bw_gbs} GB/s")
    print(f"measured p50 delta: {out['measured_p50_delta_ms']:.2f} ms")
    print(f"gate cold<=20: {out['gate_cold_20mb']}   gate >=2ms: {out['gate_2ms']}")
    if args.json:
        json.dump(out, open(args.json, "w", encoding="utf-8"), indent=1)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
