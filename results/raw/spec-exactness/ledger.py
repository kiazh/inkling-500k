# CPU-only derivation of the mismatch ledger from the committed raw logs.
# No GPU, no build. Reads results/raw/spec-verify/{g1,exact4,exact4b,stage8,stage9}.log
# and writes ledger.txt next to this file.
import re, os, collections

RAW = r"C:\Users\kiash\inkling-500k\results\raw\spec-verify"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ledger.txt")

MIS = re.compile(r"SPEC MISMATCH pass (\d+) row (\d+): m=4 argmax (\d+) vs m=1 (\d+) \(pos (\d+)\)")
EMIT = re.compile(r"SPEC EMIT MISMATCH pass (\d+): emitted\[(\d+)\] (\d+) vs greedy (\d+) at pos (\d+)")
LOGIT = re.compile(r"spec logits pass (\d+) row (\d+): vs m=1 max_abs ([\d.e+-]+) cos ([\d.]+)")
PASSMS = re.compile(r"pass GPU submit->idle p50 ([\d.]+) ms")
CMDS = re.compile(r"last pass commands: dispatch (\d+) barrier (\d+) copy (\d+)")
TOT = re.compile(r"spec-check: (\d+) mismatch")
FPASS = re.compile(r"== spec check: (\d+) passes, (\d+) emitted")

def parse(name):
    p = os.path.join(RAW, name)
    if not os.path.exists(p):
        return None
    rows, emits, logits = [], [], []
    p50 = cmds = tot = passes = None
    with open(p, "r", errors="replace") as f:
        for line in f:
            m = MIS.search(line)
            if m:
                rows.append(tuple(int(x) for x in m.groups()))
                continue
            m = EMIT.search(line)
            if m:
                emits.append(tuple(int(x) for x in m.groups()))
                continue
            m = LOGIT.search(line)
            if m:
                logits.append((int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))))
                continue
            m = PASSMS.search(line)
            if m:
                p50 = float(m.group(1)); continue
            m = CMDS.search(line)
            if m:
                cmds = tuple(int(x) for x in m.groups()); continue
            m = TOT.search(line)
            if m:
                tot = int(m.group(1)); continue
            m = FPASS.search(line)
            if m:
                passes = (int(m.group(1)), int(m.group(2)))
    return dict(name=name, rows=rows, emits=emits, logits=logits, p50=p50, cmds=cmds, tot=tot, passes=passes)

out = []
def w(s=""):
    out.append(s)

for name in ["g1.log", "exact4.log", "exact4b.log"]:
    d = parse(name)
    if not d:
        continue
    w("=" * 78)
    w(f"RAW {name}")
    w(f"  pass p50 {d['p50']} ms; last-pass dispatch/barrier/copy {d['cmds']}; "
      f"passes/emitted {d['passes']}; harness total {d['tot']}")
    by_row = collections.Counter(r[1] for r in d["rows"])
    w(f"  mismatch lines {len(d['rows'])}; by row {dict(sorted(by_row.items()))}")
    mx = max((r[0] for r in d["rows"]), default=0)
    per_pass = collections.Counter(r[0] for r in d["rows"])
    clean = [p for p in range(1, mx + 1) if per_pass[p] == 0]
    w(f"  passes with >=1 mismatch: {len(per_pass)} of {mx}; clean passes: {len(clean)}")
    w(f"  first 12 mismatch lines: {d['rows'][:12]}")
    w(f"  emit mismatches: {len(d['emits'])}; first 4: {d['emits'][:4]}")
    w(f"  logit rows printed: {len(d['logits'])}")
    for (p, r, ma, cos) in d["logits"][:8]:
        w(f"    pass {p} row {r}: max_abs {ma:.3e} cos {cos:.9f}")

# pair-wise: how many of exact4b's 97 are at passes 1..N before any emit mismatch
d = parse("exact4b.log")
if d:
    first_emit_pass = min((e[0] for e in d["emits"]), default=None)
    first_mis_pass = min(r[0] for r in d["rows"])
    w("=" * 78)
    w(f"exact4b: first mismatch pass {first_mis_pass}, first emit mismatch pass {first_emit_pass}")
    early = [r for r in d["rows"] if r[0] < (first_emit_pass or 10**9)]
    w(f"exact4b: mismatches in passes strictly before the first emit mismatch: {len(early)}")
    w(f"exact4b: the first three passes' mismatch rows: "
      f"{[(r[0], r[1], r[4]) for r in d['rows'] if r[0] <= 3]}")

# stage8/9 first-divergence lines
for name in ["stage8.log", "stage9.log"]:
    p = os.path.join(RAW, name)
    if not os.path.exists(p):
        continue
    with open(p, errors="replace") as f:
        txt = f.read()
    w("=" * 78)
    w(f"RAW {name}")
    for line in txt.splitlines():
        if "FIRST DIVERGENCE" in line or line.strip().startswith("visit 0 vs m=1"):
            w("  " + line.strip()[:900])

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
print("\nwrote", OUT)
