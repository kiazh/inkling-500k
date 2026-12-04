import re
from pathlib import Path

src = Path("results/raw/agentic-code/full-engine.diff").read_text(encoding="utf-8")
lines = src.splitlines(keepends=True)
keep_old = {6464, 6480, 6498, 6533, 7195}
out = []
keep = False
started = False
for ln in lines:
    if ln.startswith("@@"):
        started = True
        m = re.match(r"@@ -(\d+),", ln)
        keep = bool(m) and int(m.group(1)) in keep_old
    elif not started and (ln.startswith("diff --git") or ln.startswith("index ")
                          or ln.startswith("--- ") or ln.startswith("+++ ")):
        out.append(ln)
        continue
    if keep:
        out.append(ln)
Path("patches").mkdir(exist_ok=True)
Path("patches/agentic-session.patch").write_text("".join(out), encoding="utf-8")
print("hunks", sum(1 for l in out if l.startswith("@@")), "lines", len(out))
