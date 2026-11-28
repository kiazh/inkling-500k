#!/usr/bin/env python3
"""Summarize 128K spec-decode result.json files into a table."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw" / "spec-128k"


def main():
    dirs = sorted([p for p in RAW.iterdir() if (p / "result.json").exists()])
    rows = []
    for d in dirs:
        r = json.loads((d / "result.json").read_text())
        mean_len = r.get("mean_acc_len") or 1.0
        n = r.get("predicted_n") or 0
        ms = r.get("predicted_ms") or 0.0
        acc = r.get("spec_acc_tokens") or 0
        verif = (r.get("spec_calls") or [0, 0, 0])[2]
        passes = n - acc if acc else n
        rows.append({
            "tag": r.get("tag", d.name),
            "spec": r.get("spec_type", "-"),
            "cond_len": mean_len,
            "tok_per_pass": round(n / passes, 3) if passes else None,
            "tok_s": r.get("decode_tok_s"),
            "passes": passes,
            "ms_pass": round(ms / passes, 2) if passes else None,
            "draft_ms_pass": round((r.get("spec_dur_draft_ms") or 0) / max(1, (r.get("spec_calls") or [0, 0, 0])[1]), 3),
            "acc_rate": r.get("draft_accept_ratio"),
            "verif_steps": verif,
            "cached": r.get("cached_n_tokens"),
            "checkpoint": r.get("checkpoint_mode"),
        })
    keys = ["tag", "spec", "cond_len", "tok_per_pass", "tok_s", "passes", "ms_pass", "draft_ms_pass", "acc_rate", "verif_steps", "cached", "checkpoint"]
    print("| " + " | ".join(keys) + " |")
    print("|" + "|".join(["---"] * len(keys)) + "|")
    for row in rows:
        print("| " + " | ".join(str(row[k]) for k in keys) + " |")


if __name__ == "__main__":
    main()
