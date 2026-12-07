"""Dump the ggml type of every tensor group in the Qwen4 GGUF, so a requantize
command can pin each non-expert group to the type it already has (bit-identical copy)."""
import glob, os, re, sys, collections
sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
m = import_module("gguf-budget")

TYPES = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0",
         9: "q8_1", 10: "q2_k", 11: "q3_k", 12: "q4_k", 13: "q5_k", 14: "q6_k",
         15: "q8_k", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s",
         20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs", 28: "f64",
         29: "iq1_m", 30: "bf16", 34: "tq1_0", 35: "tq2_0", 39: "mxfp4",
         40: "nvfp4", 41: "q1_0", 42: "q2_0", 43: "f8_e4m3"}

def group(name):
    n = re.sub(r"^blk\.\d+\.", "", name)
    if "exps" in n and "shexp" not in n:
        return "ROUTED-EXPERTS"
    return n.rsplit(".", 1)[0] if "." in n else n

rows = collections.defaultdict(lambda: collections.defaultdict(int))
for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "models", "qwen4", "*.gguf"))):
    _, ts = m.read_gguf(p)
    for t in ts:
        rows[group(t["name"])][TYPES.get(t["type"], str(t["type"]))] += t["bytes"]

print(f"{'group':34s} {'types':40s} {'GiB':>7s}")
for g in sorted(rows, key=lambda k: -sum(rows[k].values())):
    types = ", ".join(f"{k}:{v/2**30:.2f}" for k, v in sorted(rows[g].items(), key=lambda x: -x[1]))
    print(f"{g:34s} {types:40s} {sum(rows[g].values())/2**30:7.2f}")

print("\n--- per-layer routed expert types ---")
for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "models", "qwen4", "*.gguf"))):
    _, ts = m.read_gguf(p)
    per = collections.defaultdict(set)
    for t in ts:
        if "exps" in t["name"] and "shexp" not in t["name"]:
            per[int(t["name"].split(".")[1])].add(TYPES.get(t["type"], str(t["type"])))
    print(" ".join(f"{l}:{'/'.join(sorted(v))}" for l, v in sorted(per.items())))
