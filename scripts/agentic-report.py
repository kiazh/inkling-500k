#!/usr/bin/env python3
"""Summarize the persistent agentic harness runs.

Reads results/raw/agentic-code/ctx-*/summary.json and prints one markdown
table plus the gate arithmetic. No model claims: every number comes from the
harness summary or the engine's own stderr.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw" / "agentic-code"


def load(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001
        print(f"skip {path}: {exc}", file=sys.stderr)
        return None


def ms(v):
    return f"{v:.0f}" if v is not None else "-"


def main():
    rows = []
    for path in sorted(RAW.glob("ctx-*/summary.json")):
        d = load(path)
        if d:
            rows.append(d)
    if not rows:
        print("no summaries under", RAW)
        return 1

    print("# agentic-code harness summary\n")
    print("| ctx | ckpt | cold start s | turns | warm turn ms | warm tok/s | cold turn ms | cold start s | speedup | QA |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for d in rows:
        turns = d.get("turns") or []
        cold = d.get("cold") or []
        warm_ms = sum(t["turn_ms"] for t in turns) / max(1, len(turns))
        warm_tps = sum(t["tok_s"] for t in turns) / max(1, len(turns))
        cold_ms = sum(c["wall_ms"] for c in cold) / max(1, len(cold)) if cold else None
        cold_start = cold[0]["cold_start_ms"] if cold else None
        # End-to-end for the same 3 turns: session pays the cold start once,
        # then warm turns; the per-process baseline pays a cold start per turn.
        warm_total = d.get("warm_total_ms") or (d.get("cold_start_ms", 0) + sum(t["turn_ms"] for t in turns))
        cold_total = d.get("cold_total_ms") or (sum(c["wall_ms"] for c in cold) if cold else None)
        speed = (cold_total / warm_total) if cold_total and warm_total else None
        qa = d.get("qa") or []
        qa_s = "not run"
        if qa:
            qa_s = f"{sum(1 for q in qa if q['equal'])}/{len(qa)} token-equal"
        print(
            f"| {d['ctx']} | {d['ckpt']} | {d['cold_start_ms']/1000:.2f} | {len(turns)} | "
            f"{ms(warm_ms)} | {warm_tps:.2f} | {ms(cold_ms)} | "
            f"{(cold_start/1000 if cold_start else 0):.2f} | "
            f"{('%.2fx' % speed) if speed else '-'} | {qa_s} |"
        )

    print("\n## per turn\n")
    print("| ctx | turn | prompt tok | TTFT ms | turn ms | ntok | tok/s | pos |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    for d in rows:
        for t in d.get("turns") or []:
            print(
                f"| {d['ctx']} | {t['id']} | {t.get('prompt_tok','-')} | {t['ttft_ms']:.0f} | "
                f"{t['turn_ms']:.0f} | {t['ntok']} | {t['tok_s']:.2f} | {t['pos']} |"
            )

    print("\n## cold baseline (fresh process per turn, full prefix prefill)\n")
    print("| ctx | turn | cold start ms | TTFT ms | wall ms | ntok | tok/s |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for d in rows:
        for i, c in enumerate(d.get("cold") or []):
            print(
                f"| {d['ctx']} | {i+1} | {c['cold_start_ms']:.0f} | {c['ttft_ms']:.0f} | "
                f"{c['wall_ms']:.0f} | {c['ntok']} | {c['tok_s']:.2f} |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
