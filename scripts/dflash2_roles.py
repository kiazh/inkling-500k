import json, sys
d = json.load(open(r"C:\Users\kiash\inkling-500k\models\dflash2\tensor_map.json"))
print(f"{'role':28s} {'params':>14s} {'bytes':>12s}")
for k, v in d["per_role"].items():
    print(f"{k:28s} {v['params']:>14,d} {v['bytes']:>12,d}")
print(f"{'TOTAL':28s} {sum(v['params'] for v in d['per_role'].values()):>14,d} {sum(v['bytes'] for v in d['per_role'].values()):>12,d}")
# per-layer uniformity
lay = {}
for t in d["tensors"]:
    if t["name"].startswith("layers."):
        i = int(t["name"].split(".")[1])
        lay.setdefault(i, [0, 0])
        lay[i][0] += 1
        lay[i][1] += t["bytes"]
print("layers:", {k: v for k, v in lay.items()})
