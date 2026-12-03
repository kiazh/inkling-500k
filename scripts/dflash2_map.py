"""Parse the DFlash2 safetensors header without loading weights; emit the tensor map.

Usage: python scripts/dflash2_map.py [--json OUT]
"""
import json
import struct
import sys
from collections import defaultdict

PATH = r"C:\Users\kiash\inkling-500k\models\dflash2\model.safetensors"


def role_of(name: str) -> str:
    if name == "fc.weight":
        return "fc 9216->2304"
    if name == "hidden_norm.weight":
        return "fc norm"
    if name == "norm.weight":
        return "final norm"
    if ".self_attn.q_norm" in name or ".self_attn.k_norm" in name:
        return "q/k norm"
    if "candidate_selector.predecessor_codebook" in name:
        return "selector codebook prev"
    if "candidate_selector.successor_codebook" in name:
        return "selector codebook next"
    if "candidate_selector.hidden_projection" in name:
        return "selector hidden proj"
    if ".attention_conv.base_kernel" in name:
        return "conv base (attn)"
    if ".attention_conv.kernel_projection" in name:
        return "conv proj (attn)"
    if ".mlp_conv.base_kernel" in name:
        return "conv base (mlp)"
    if ".mlp_conv.kernel_projection" in name:
        return "conv proj (mlp)"
    if ".self_attn.q_proj" in name:
        return "q proj"
    if ".self_attn.k_proj" in name:
        return "k proj"
    if ".self_attn.v_proj" in name:
        return "v proj"
    if ".self_attn.o_proj" in name:
        return "o proj"
    if ".mlp.gate_proj" in name:
        return "mlp gate"
    if ".mlp.up_proj" in name:
        return "mlp up"
    if ".mlp.down_proj" in name:
        return "mlp down"
    if ".input_layernorm" in name:
        return "input norm"
    if ".post_attention_layernorm" in name:
        return "post-attn norm"
    return "OTHER"


def main():
    with open(PATH, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = hdr.pop("__metadata__", None)
    rows = []
    total = 0
    per_role = defaultdict(lambda: [0, 0])
    for name, t in sorted(hdr.items()):
        shape = t["shape"]
        dt = t["dtype"]
        bpe = {"BF16": 2, "F16": 2, "F32": 4}[dt]
        numel = 1
        for s in shape:
            numel *= s
        nbytes = numel * bpe
        total += nbytes
        role = role_of(name)
        per_role[role][0] += numel
        per_role[role][1] += nbytes
        rows.append({"name": name, "shape": shape, "dtype": dt, "bytes": nbytes, "role": role})
    out = {
        "path": PATH,
        "metadata": meta,
        "header_bytes": n,
        "n_tensors": len(rows),
        "total_params": total // 2,
        "total_bytes": total,
        "tensors": rows,
        "per_role": {k: {"params": v[0], "bytes": v[1]} for k, v in sorted(per_role.items())},
    }
    print(json.dumps(out, indent=1))
    if "--json" in sys.argv:
        p = sys.argv[sys.argv.index("--json") + 1]
        with open(p, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
