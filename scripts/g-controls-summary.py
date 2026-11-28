#!/usr/bin/env python3
"""Consolidate the Track G 4K/32K control runs."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "raw" / "g-controls"

RUNS = [
    ("g4k-allgpu", 4096, "all-GPU (ncmoe 0)", "default", "-np 1"),
    ("g4k-base-ncmoe6", 4096, "ncmoe 6", "default", "-np 1"),
    ("g4k-cache0", 4096, "ncmoe 6", "--cache-ram 0", "-np 1"),
    ("g4k-par1", 4096, "ncmoe 6", "default", "--parallel 1"),
    ("g4k-ot-outer", 4096, "ot outer experts CPU", "default", "-np 1"),
    ("g32k-allgpu", 32768, "all-GPU (ncmoe 0)", "default", "-np 1"),
    ("g32k-base-ncmoe6", 32768, "ncmoe 6", "default", "-np 1"),
    ("g32k-cache0", 32768, "ncmoe 6", "--cache-ram 0", "-np 1"),
    ("g32k-par1", 32768, "ncmoe 6", "default", "--parallel 1"),
    ("g32k-ot-outer", 32768, "ot outer experts CPU", "default", "-np 1"),
]


def parse(run: str) -> dict:
    raw = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts" / "parse-counters.py"),
         str(ROOT / "results" / "raw" / run)],
        text=True,
    )
    return json.loads(raw)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for run, ctx, placement, cache, parallel in RUNS:
        d = parse(run)
        rows.append({
            "run": run,
            "ctx": ctx,
            "placement": placement,
            "cache_ram": cache,
            "parallel": parallel,
            "prefill_tok_s": float(d["done_prompt_tok_s"]),
            "decode_tok_s": float(d["done_decode_tok_s"]),
            "working_set_mib_max": d.get("working_set_mib_max"),
            "private_mib_max": d.get("private_mib_max"),
            "gpu_process_dedicated_mib_max": d.get("gpu_process_dedicated_mib_max"),
            "gpu_adapter_dedicated_mib_max": d.get("gpu_adapter_dedicated_mib_max"),
            "gpu_adapter_shared_mib_max": d.get("gpu_adapter_shared_mib_max"),
            "available_mib_min": d.get("available_mib_min"),
            "pf_delta_mib": d.get("pf_delta_mib"),
            "contended": d.get("done_contended"),
        })
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines = [
        "# Track G controls: measured on RX 6700 10 GB / i7-8700 / 16 GB",
        "",
        "Server: llama.cpp b12810 (ca123ba76), Vulkan0. Model: Inkling-2-Mini-UD-IQ2_XXS",
        "(SHA-256 2f953a44...c544). CTK/CTV q4_0, -fa on, -ub 256, -t/-tb 8, -np 1.",
        "Each run is one cold request, cache_prompt=false, 128 generated tokens.",
        "`contended=False` means no second llama-server or vk-bench overlapped the run.",
        "",
        "| run | ctx | placement | cache-ram | parallel | prefill tok/s | decode tok/s | vs base | WS MiB | private MiB | GPU proc MiB | adapter MiB | adapter shared MiB | avail min MiB | pf delta MiB |",
        "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ctx in (4096, 32768):
        base = next(r for r in rows if r["ctx"] == ctx and r["run"].endswith("base-ncmoe6"))
        for r in rows:
            if r["ctx"] != ctx:
                continue
            pct = (r["decode_tok_s"] / base["decode_tok_s"] - 1) * 100
            lines.append(
                f"| {r['run']} | {r['ctx']} | {r['placement']} | {r['cache_ram']} | {r['parallel']} | "
                f"{r['prefill_tok_s']:.2f} | {r['decode_tok_s']:.2f} | {pct:+.1f}% | "
                f"{r['working_set_mib_max']:.0f} | {r['private_mib_max']:.0f} | "
                f"{r['gpu_process_dedicated_mib_max']:.0f} | {r['gpu_adapter_dedicated_mib_max']:.0f} | "
                f"{r['gpu_adapter_shared_mib_max']:.0f} | {r['available_mib_min']:.0f} | {r['pf_delta_mib']:+d} |"
            )
    lines += [
        "",
        "Notes:",
        "- `all-GPU` is the fastest short-context config but leaves only ~416 MiB free at 32K",
        "  and cannot be extended to 128K (KV adds ~1.0 GiB).",
        "- `ot-outer` frees ~1.9 GiB of GPU memory but pays ~20% decode for CPU postlude experts.",
        "- `--cache-ram 0` and `--parallel 1` are neutral within run-to-run noise; `-np 1` and",
        "  `--parallel 1` are the same server option.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
