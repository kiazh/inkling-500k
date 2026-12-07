"""Parse llama-bench JSON that has the Vulkan device banner prefixed to stdout."""
import json, glob, os, sys

pat = sys.argv[1] if len(sys.argv) > 1 else "results/raw/qwen/bench-iq2s_*.txt"
rows = []
for p in sorted(glob.glob(pat)):
    s = open(p, encoding="utf-8", errors="replace").read()
    i = s.find("[")
    if i < 0:
        print(os.path.basename(p), "no json")
        continue
    try:
        d = json.loads(s[i:])
    except Exception as e:
        print(os.path.basename(p), "PARSE", e)
        continue
    for r in d:
        name = os.path.basename(p).replace("bench-", "").replace(".txt", "")
        rows.append((name, r))
        be = r.get("backend_name") or r.get("model_type") or "?"
        print(f"{name:34s} tg={r['avg_ts']:7.2f} +/-{r['stddev_ts']:5.2f} tok/s  "
              f"backend={str(be):<12s} n_gen={r['n_gen']} n_prompt={r['n_prompt']}")

print()
if rows:
    best = max(rows, key=lambda x: x[1]["avg_ts"])
    print(f"best: {best[0]} = {best[1]['avg_ts']:.2f} tok/s")
