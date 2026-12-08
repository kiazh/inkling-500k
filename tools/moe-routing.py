"""Rank experts by how often the model actually routes to them.

Reads the binary dump produced with QWEN4_MOE_DUMP=<path> (see the capture in
llama-context.cpp). Record format, little-endian:

    uint32 layer, uint32 n_expert, uint32 n_tokens, float probs[n_expert * n_tokens]

Each record is one MoE block for one ubatch of router probabilities. The top-k selection is
recomputed here rather than read from the graph, because with the fused top-k-MoE path the
selection tensor is never materialised as a buffer.

Counting the top-8 per token, per layer, gives the usage ranking REAP uses. The static
router-column-norm guess in prune-experts.py is only a proxy; this is the real signal.

Usage:
    python tools/moe-routing.py results/raw/qwen/moe_dump.bin --out results/raw/qwen/routing.json
"""
import argparse, collections, json, struct, sys
from pathlib import Path

import numpy as np

N_USED = 8


def topk_indices(row, k):
    # partial selection: k is 8, n_expert is 256 - sorting the row is fine at this size
    order = sorted(range(len(row)), key=lambda i: row[i], reverse=True)
    return order[:k]


def load(path, n_used=N_USED):
    counts = collections.defaultdict(collections.Counter)
    tokens = collections.Counter()
    n_rec = 0
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    while off + 12 <= len(data):
        layer, n_expert, n_tok = struct.unpack_from("<III", data, off)
        off += 12
        n = n_expert * n_tok
        if off + 4 * n > len(data):
            break
        probs = np.frombuffer(data, dtype=np.float32, count=n, offset=off).reshape(n_tok, n_expert)
        off += 4 * n
        c = counts[layer]
        # argpartition is O(n) per row; 50K tokens/layer makes a full sort too slow
        top = np.argpartition(-probs, n_used - 1, axis=1)[:, :n_used]
        for e, v in zip(*np.unique(top, return_counts=True)):
            c[int(e)] += int(v)
        tokens[layer] += n_tok
        n_rec += 1
    return counts, tokens, n_rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=int, default=152)
    args = ap.parse_args()

    counts, tokens, n_rec = load(args.dump)
    if not counts:
        print("no records parsed", file=sys.stderr)
        return 2

    layers = sorted(counts)
    print(f"records={n_rec} layers={len(layers)} tokens_per_layer~{tokens[layers[0]]}")

    ranking = {}
    covs = []
    for l in layers:
        c = counts[l]
        seen = sum(c.values()) or 1
        ranked = [e for e, _ in c.most_common()]
        ranked += [e for e in range(256) if e not in c]
        ranking[str(l)] = ranked
        cov = sum(c[e] for e in ranked[: args.keep]) / seen
        covs.append(cov)
        if l in (layers[0], layers[-1]):
            top = c.most_common(5)
            print(f"  layer {l}: total_sel={seen} top5={[(e, round(v/seen*100,1)) for e, v in top]} "
                  f"keep{args.keep}_covers={cov*100:.1f}%")

    print(f"keep {args.keep}: mean coverage {sum(covs)/len(covs)*100:.1f}% "
          f"min {min(covs)*100:.1f}% max {max(covs)*100:.1f}%")
    unused = sum(1 for l in layers if len(counts[l]) == 0)
    distinct = [len(counts[l]) for l in layers]
    print(f"distinct experts seen per layer: min {min(distinct)} max {max(distinct)}")

    Path(args.out).write_text(json.dumps({"keep": args.keep, "ranking": ranking,
                                          "counts": {str(l): [int(counts[l][e]) for e in range(256)]
                                                     for l in layers}},
                                         ), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
