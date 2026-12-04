import re
import sys
from pathlib import Path

vis = Path(sys.argv[1] if len(sys.argv) > 1 else "results/raw/disp/visits-baseline.log").read_text(encoding="utf-8", errors="ignore")
base = None
rows = []
for line in vis.splitlines():
    m = re.search(r"visit-bench (\S+)\s+([\d.]+) ms/token.*dispatch ([\d.]+)/tok.*barrier ([\d.]+)/tok.*copy ([\d.]+)/tok", line)
    if not m:
        continue
    name, ms, disp, bar, copy = m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
    if name == "baseline":
        base = (disp, bar, ms)
    rows.append((name, ms, disp, bar))
print("baseline", base)
print("phase, dispatches_removed, barriers_removed, ms_delta (baseline - phase)")
for name, ms, disp, bar in rows:
    if name == "baseline":
        continue
    print(f"{name}, {base[0]-disp:.0f}, {base[1]-bar:.0f}, {base[2]-ms:+.2f}")

rpt = Path(sys.argv[2] if len(sys.argv) > 2 else "results/raw/disp/rpt-baseline.log").read_text(encoding="utf-8", errors="ignore")
print("\nrpt phase, ms/token, us/occ")
for line in rpt.splitlines():
    m = re.search(r"rpt (\S+)\s+occ\s+(\d+).*slope\s+(-?[\d.]+) ms/tok\s+(-?[\d.]+) us/occ", line)
    if m:
        print(f"{m.group(1)}, {float(m.group(3))/4:.2f}, {float(m.group(4)):.1f}")
