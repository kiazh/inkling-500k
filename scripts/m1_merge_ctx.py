"""Merge the per-question m=1 transcripts into one transcript and score it.

Reads results/raw/quality-500k/<name>-k01.md .. k10.md (one serve process per
question, used because the box restarts kill longer runs), writes <name>.md and
<name>.score.txt, and prints the p50/TTFT medians.
"""
import glob
import os
import re
import statistics as st
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "results", "raw", "quality-500k")
name = sys.argv[1] if len(sys.argv) > 1 else "ctx32k-c7"
parts = []
for i in range(1, 11):
    p = os.path.join(RAW, f"{name}-k{i:02d}.md")
    if not os.path.exists(p):
        print(f"missing {os.path.basename(p)}")
        continue
    txt = open(p, encoding="utf-8", errors="replace").read()
    # keep the first header once, then each question block
    idx = txt.find("## k")
    parts.append((txt[:idx] if not parts else "", txt[idx:]))
if not parts:
    raise SystemExit("no parts")
out = os.path.join(RAW, name + ".md")
with open(out, "w", encoding="utf-8") as f:
    f.write(parts[0][0])
    for _, body in parts:
        f.write(body)
print("wrote", out, f"{len(parts)} questions")

p50, ttft, cold = [], [], []
for p in glob.glob(os.path.join(RAW, f"{name}-k*.md")):
    t = open(p, encoding="utf-8", errors="replace").read()
    p50 += [int(x) for x in re.findall(r"p50 (\d+) ms", t)]
    ttft += [int(x) for x in re.findall(r"TTFT (\d+) ms", t)]
    cold += [float(x) for x in re.findall(r"\(([\d.]+) MB/tok\)", t)]
if p50:
    print(f"p50 median {st.median(p50):.0f} ms  ttft median {st.median(ttft):.0f} ms  "
          f"cold median {st.median(cold):.1f} MB/tok  n={len(p50)}")
sc = subprocess.run([os.path.join(ROOT, ".venv-scraper", "Scripts", "python.exe"),
                     os.path.join(ROOT, "scripts", "qa-groundtruth.py"),
                     "--fixture", os.path.join(ROOT, "fixtures", "qa-gt16k.json"),
                     "--transcript", out], capture_output=True, text=True)
open(os.path.join(RAW, name + ".score.txt"), "w", encoding="utf-8").write(sc.stdout + sc.stderr)
print(sc.stdout.strip().splitlines()[-1] if sc.stdout.strip() else sc.stderr)
