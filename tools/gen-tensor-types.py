"""Generate a llama-quantize --tensor-type-file that pins EVERY tensor to the type
it already has, except the routed expert stacks, which go to the fast repacked kernel.

Why: llama-quantize copies a tensor verbatim when the requested type equals its
current type (src/llama-quant.cpp:3630). With one rule per tensor, the output file
is bit-identical to the input everywhere except the experts.
"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
m = import_module("gguf-budget")

TYPES = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0",
         9: "q8_1", 10: "q2_k", 11: "q3_k", 12: "q4_k", 13: "q5_k", 14: "q6_k",
         15: "q8_k", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s",
         20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs", 28: "f64",
         29: "iq1_m", 30: "bf16", 34: "tq1_0", 35: "tq2_0", 39: "mxfp4",
         40: "nvfp4", 41: "q1_0", 42: "q2_0", 43: "f8_e4m3"}

target = sys.argv[1] if len(sys.argv) > 1 else "q2_K"
out_path = sys.argv[2] if len(sys.argv) > 2 else "tools/qwen4-req.types"
# --expert-layers N: only the first N layers' expert stacks get the target type;
# every other tensor (including the remaining experts) is pinned to its current type.
# Used as a pipeline control: one layer at a high-precision target should not move quality.
only_layers = None
if len(sys.argv) > 3:
    only_layers = int(sys.argv[3])

lines, n_expert, n_keep = [], 0, 0
all_gguf = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "models", "qwen4", "*.gguf")))
# Only the original shards. A requantized single-file model in the same directory would
# otherwise be globbed too and produce doubled rules (1824 instead of 912).
shards = [p for p in all_gguf if "-of-00002" in os.path.basename(p)]
if shards:
    all_gguf = shards
for p in all_gguf:
    _, ts = m.read_gguf(p)
    for t in ts:
        cur = TYPES.get(t["type"])
        if cur is None:
            raise SystemExit(f"unknown ggml type id {t['type']} on {t['name']}")
        is_expert = "exps" in t["name"] and "shexp" not in t["name"] and t["dims"] and len(t["dims"]) >= 2
        if is_expert and only_layers is not None:
            layer = int(t["name"].split(".")[1])
            is_expert = layer < only_layers
        new = target if is_expert else cur
        if is_expert:
            n_expert += 1
        else:
            n_keep += 1
        lines.append(f"{t['name']}={new}")

with open(out_path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print(f"wrote {out_path}: {len(lines)} rules, {n_expert} tensors -> {target}, {n_keep} pinned to current type")
import collections
c = collections.Counter(l.split("=")[1] for l in lines)
print("target types:", dict(c))
