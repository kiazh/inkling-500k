#!/usr/bin/env python3
"""Summarize typeperf counters captured by run-g-control.ps1."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def main() -> int:
    run_dir = Path(sys.argv[1])
    csv_path = run_dir / "counters.csv"
    pid_path = run_dir / "server.pid"
    pid = pid_path.read_text().strip() if pid_path.exists() else ""
    with csv_path.open(newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    data = rows[1:]

    def idx(pattern: str, contains_all=()) -> list[int]:
        out = []
        for i, name in enumerate(header):
            if pattern in name and all(c in name for c in contains_all):
                out.append(i)
        return out

    ws = idx(r"Process(llama-server)\Working Set")
    priv = idx(r"Process(llama-server)\Private Bytes")
    pfb = idx(r"Process(llama-server)\Page File Bytes")
    avail = idx(r"Memory\Available Bytes")
    pct = idx(r"Paging File(_Total)\% Usage")
    gpu_proc_ded = idx("GPU Process Memory", (f"pid_{pid}_", "Dedicated Usage"))
    gpu_proc_sh = idx("GPU Process Memory", (f"pid_{pid}_", "Shared Usage"))
    gpu_ad_ded = idx("GPU Adapter Memory", ("Dedicated Usage",))
    gpu_ad_sh = idx("GPU Adapter Memory", ("Shared Usage",))

    def values(indices):
        vals = []
        for row in data:
            for i in indices:
                try:
                    vals.append(float(row[i]))
                except (IndexError, ValueError):
                    pass
        return vals

    def mib(v):
        return round(v / (1024 * 1024), 1)

    summary = {"pid": pid, "samples": len(data)}
    for key, indices in (("working_set_mib", ws), ("private_mib", priv), ("pagefile_mib", pfb),
                         ("available_mib", avail)):
        vals = values(indices)
        if vals:
            summary[f"{key}_max"] = mib(max(vals))
            summary[f"{key}_min"] = mib(min(vals))
    vals = values(gpu_proc_ded)
    if vals:
        summary["gpu_process_dedicated_mib_max"] = mib(max(vals))
    vals = values(gpu_proc_sh)
    if vals:
        summary["gpu_process_shared_mib_max"] = mib(max(vals))
    vals = values(gpu_ad_ded)
    if vals:
        summary["gpu_adapter_dedicated_mib_max"] = mib(max(vals))
    vals = values(gpu_ad_sh)
    if vals:
        summary["gpu_adapter_shared_mib_max"] = mib(max(vals))
    vals = values(pct)
    if vals:
        summary["pagefile_pct_max"] = round(max(vals), 2)

    load = {}
    for line in (run_dir / "load.txt").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            load[k] = v
    summary["pf_before_mib"] = load.get("pf_before_MiB")
    pf_after = load.get("pf_after_MiB", "").split()[0] if load.get("pf_after_MiB") else ""
    summary["pf_after_mib"] = pf_after
    summary["pf_delta_mib"] = (int(pf_after) - int(load["pf_before_MiB"])
                               if pf_after and "pf_before_MiB" in load else None)

    done = {}
    done_path = run_dir / "done.txt"
    if done_path.exists():
        for line in done_path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                done[k] = v
    summary.update({f"done_{k}": v for k, v in done.items()})
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
