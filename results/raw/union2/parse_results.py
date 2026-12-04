#!/usr/bin/env python3
"""Parse the union2 gate logs into one table. Read-only; prints what the raw logs say."""
import json, re, sys
from pathlib import Path

RAW = Path(r"C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2")

def read(name):
    p = RAW / name
    return p.read_text(errors="replace") if p.exists() else ""

def spec(name):
    t = read(name)
    out = {}
    m = re.search(r"== spec (check|run): (\d+) passes, (\d+) emitted tokens", t)
    if m: out.update(passes=int(m.group(2)), emitted=int(m.group(3)))
    m = re.search(r"pass GPU submit->idle p50 ([\d.]+) ms p95 ([\d.]+) ms; record p50 ([\d.]+) ms; wall ([\d.]+) s", t)
    if m: out.update(p50=float(m.group(1)), p95=float(m.group(2)), wall=float(m.group(4)))
    m = re.search(r"last pass commands: dispatch (\d+) barrier (\d+) copy (\d+)", t)
    if m: out.update(dispatch=int(m.group(1)), barrier=int(m.group(2)), copy=int(m.group(3)))
    out["mismatch"] = len(re.findall(r"SPEC MISMATCH", t))
    out["emit_mismatch"] = len(re.findall(r"SPEC EMIT MISMATCH", t))
    out["pass"] = "spec-check: PASS" in t
    return out

def ab(name):
    t = read(name)
    out = {}
    for m in re.finditer(r"spec attn AB pass (\d+) layer (\d+) row0: (?:max_abs ([\d.e+-]+) cos ([\d.]+) nz (\d+)|NOT RUN)", t):
        out.setdefault("rows", []).append(dict(pass_=int(m.group(1)), layer=int(m.group(2)),
                                                max_abs=m.group(3), cos=m.group(4), nz=m.group(5)))
    return out

def count(name):
    t = read(name)
    m = re.search(r"count-commands/token \(mode (\d+)\): dispatch (\d+) barrier (\d+) skipped-empty (\d+) copy (\d+)", t)
    return dict(dispatch=int(m.group(2)), barrier=int(m.group(3)), skipped=int(m.group(4)), copy=int(m.group(5))) if m else {}

def m1(name):
    t = read(name)
    m = re.search(r"answer (\d+) tok .* in ([\d.]+) s = ([\d.]+) tok/s; p50 (\d+) ms p95 (\d+) ms", t)
    return dict(tokens=int(m.group(1)), s=float(m.group(2)), tps=float(m.group(3)), p50=int(m.group(4))) if m else {}

def ids(name):
    p = RAW / name
    if not p.exists(): return []
    txt = p.read_text().strip()
    return [int(x) for x in txt.split(",")] if txt and not txt.startswith("{") else json.loads(txt.splitlines()[0])["answer_ids"]

print("== spec gates ==")
for n in ["g1-spec-exact-256.log", "g-u4-pass-union.log", "g-u4-pass-perrow.log"]:
    print(f"{n:34s} {spec(n)}")
print("\n== A/B (layer 0 SWA, layer 5 global) ==")
for n in ["g2-ab-layer0.log", "g2-ab-layer0-legacy.log", "g2-ab-layer5.log"]:
    print(f"{n:34s} {ab(n)}")
print("\n== count-commands (m=1 token) ==")
for n in ["g-u4-count-union.log", "g-u4-count-perrow.log"]:
    print(f"{n:34s} {count(n)}")
print("\n== m=1 64 ==")
for n in ["g3-m1-64-default.log", "g3-m1-64-legacy.log"]:
    print(f"{n:34s} {m1(n)}")
d = ids("g1-spec-exact-256.ids"); a = ids("g3-m1-64-default.jsonl"); b = ids("g3-m1-64-legacy.jsonl")
if a and b:
    print("m1 default vs legacy: n", len(a), len(b), "diff", sum(x != y for x, y in zip(a, b)),
          "first", [i for i, (x, y) in enumerate(zip(a, b)) if x != y][:8])
if d and a:
    dd = [i for i, (x, y) in enumerate(zip(d, a)) if x != y]
    print("spec-exact ids vs m1 default (first 64): diff", len(dd), "first", dd[:8])
