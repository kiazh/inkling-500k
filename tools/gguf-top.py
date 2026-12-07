import glob, os, sys
sys.path.insert(0, "tools")
from importlib import import_module
m = import_module("gguf-budget")
files = sorted(glob.glob("models/qwen4/*.gguf"))
for p in files:
    meta, ts = m.read_gguf(p)
    print("==", os.path.basename(p))
    for t in sorted(ts, key=lambda x: -x["bytes"])[:6]:
        print(f'  {t["name"]:40s} dims={t["dims"]} type={t["type"]} {t["bytes"]/2**30:7.2f} GiB')
