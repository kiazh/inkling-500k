"""Build a hybrid tensor-type file: only the first N layers' expert stacks are
requantized, everything else keeps its current type (bit-identical copy).

Why: at 250K the card fits ~6.2 GiB of experts. The original stacks are 9.09 GiB,
so ~14 of the 41 layers must stay on the CPU. Those CPU layers are the ones that
dominate decode time (~1.6 ms per layer), and IQ2_xxs/xs/s run on an unrepacked
kernel (102 GFLOPS) while q2_K has a repacked one (160 GFLOPS) at similar size.
So: GPU layers keep their original weights (quality untouched), CPU layers move to
q2_K to cut their cost.

Usage:
    python tools/hybrid-types.py --base tools/qwen4-exp-iq1s.types --cpu-layers 14 \
        --out tools/qwen4-hybrid14.types
"""
import argparse, re, sys

EXPERT = re.compile(r"^blk\.(\d+)\.(ffn_(?:gate|up|down)_exps)\.weight=(.+)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="full per-tensor type file")
    ap.add_argument("--cpu-layers", type=int, required=True,
                    help="first N layers stay on CPU and become q2_K")
    ap.add_argument("--cpu-type", default="q2_K")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out, changed, total_exp = [], 0, 0
    for line in open(args.base, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        m = EXPERT.match(line)
        if m:
            total_exp += 1
            layer = int(m.group(1))
            if layer < args.cpu_layers:
                line = f"{m.group(0).split('=')[0]}={args.cpu_type}"
                changed += 1
        out.append(line)

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print(f"{args.out}: {len(out)} rules, {changed}/{total_exp} expert tensors -> "
          f"{args.cpu_type} (layers 0..{args.cpu_layers-1}), rest pinned unchanged")


if __name__ == "__main__":
    sys.exit(main())
