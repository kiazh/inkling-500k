"""Fill the generated tables in docs/dflash2-port.md."""
import json, re

DOC = r"C:\Users\kiash\inkling-500k\docs\dflash2-port.md"
TM = json.load(open(r"C:\Users\kiash\inkling-500k\models\dflash2\tensor_map.json"))

rows = []
for t in TM["tensors"]:
    shape = "[" + ", ".join(str(s) for s in t["shape"]) + "]"
    rows.append(f"| `{t['name']}` | {shape} | {t['dtype']} | {t['role']} |")
table = ("| tensor | shape | dtype | role |\n|---|---|---|---|\n" + "\n".join(rows) +
         f"\n| **total** | | | **{TM['total_params']:,} params / {TM['total_bytes']:,} B** |")

roles = ["| role | params | bytes |", "|---|---:|---:|"]
for k, v in TM["per_role"].items():
    roles.append(f"| {k} | {v['params']:,} | {v['bytes']:,} |")
roles.append(f"| **total** | **{sum(v['params'] for v in TM['per_role'].values()):,}** "
             f"| **{sum(v['bytes'] for v in TM['per_role'].values()):,}** |")

run = open(r"C:\Users\kiash\inkling-500k\models\dflash2\ref_run.txt", encoding="utf-8", errors="replace").read()
run = run.strip()
fence = "```\n" + run + "\n```"

doc = open(DOC, encoding="utf-8").read()
doc = doc.replace("<!--TENSOR_TABLE-->", table)
doc = doc.replace("<!--ROLE_TABLE-->", "\n".join(roles))
doc = doc.replace("<!--REF_RUN-->", fence)
open(DOC, "w", encoding="utf-8").write(doc)
print("filled; doc bytes", len(doc))
print("remaining placeholders:", re.findall(r"<!--[A-Z_]+-->", doc))
