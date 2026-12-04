#!/usr/bin/env python3
"""Parse GGML_VK_PERF_LOGGER blocks and split draft proposes from target verifies."""
import re
import sys
import statistics
from collections import Counter, defaultdict

def parse(path):
    blocks = []
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if line == "----------------":
            if cur and cur["ops"]:
                blocks.append(cur)
            cur = {"ops": [], "total": None}
            continue
        if cur is None:
            continue
        if line.startswith("Vulkan Timings") or not line:
            continue
        m = re.match(r"^(.*): (\d+) x ([\d.]+) us = ([\d.]+) us", line)
        if m:
            cur["ops"].append((m.group(1), int(m.group(2)), float(m.group(4))))
            continue
        m = re.match(r"^Total time: ([\d.]+) us", line)
        if m:
            cur["total"] = float(m.group(1))
    if cur and cur["ops"]:
        blocks.append(cur)
    return [b for b in blocks if b["total"]]

def kind(b):
    names = " | ".join(n for n, _, _ in b["ops"])
    if "k=256" in names and "m=200058" in names:
        return "draft"
    if "m=200058" in names and ("k=2304" in names or "k=9216" in names):
        return "target"
    return "other"

for path in sys.argv[1:]:
    print("==", path)
    blocks = parse(path)
    ks = Counter(kind(b) for b in blocks)
    print("blocks", len(blocks), dict(ks))
    for k in ("draft", "target", "other"):
        sel = [b for b in blocks if kind(b) == k]
        if not sel:
            continue
        tot = [b["total"] / 1000.0 for b in sel]
        print(f"  {k}: n={len(sel)} total_ms mean={statistics.mean(tot):.2f} min={min(tot):.2f} max={max(tot):.2f}")
    # draft detail: average over the most common shape-identical blocks
    draft = [b for b in blocks if kind(b) == "draft"]
    if draft:
        med = statistics.median(b["total"] for b in draft)
        rep = min(draft, key=lambda b: abs(b["total"] - med))
        print(f"\n  representative draft block total {rep['total']/1000:.2f} ms, {sum(c for _, c, _ in rep['ops'])} dispatches")
        ops = defaultdict(lambda: [0, 0.0])
        for n, c, us in rep["ops"]:
            ops[n][0] += c
            ops[n][1] += us
        for n, (c, us) in sorted(ops.items(), key=lambda kv: -kv[1][1]):
            print(f"    {us/1000:7.2f} ms  {c:3d}x  {n}")
