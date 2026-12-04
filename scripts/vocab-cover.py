#!/usr/bin/env python3
"""Vocabulary coverage of the emitted tokens, in 256-id blocks.

Sample: the 10Q 500K dense transcripts (answer_ids, exact target tokens) plus
the 10Q 16K tap dumps (qNN.ids, greedy and T=0.6).  A hot set of N tokens is
the top N/256 blocks ranked by total emitted frequency.  The same ids are the
row map for the pruned draft LM head (target head rows are copied verbatim).
"""
import glob
import json
import os
import struct
import sys
from collections import Counter

BLOCK = 256
VOCAB = 200058
ROOT = r"C:\Users\kiash\inkling-500k"
WT = r"C:\Users\kiash\inkling-500k-wt\taps"
OUT = os.path.join(ROOT, "results", "raw", "vocab-cover")


def read_ids(path):
    with open(path, "rb") as f:
        b = f.read()
    n = len(b) // 4
    return list(struct.unpack("<%dI" % n, b[:n * 4]))


def main():
    os.makedirs(OUT, exist_ok=True)
    toks = []
    srcs = []
    qa_files = sorted(glob.glob(os.path.join(ROOT, "results", "raw", "qa-500k",
                                              "qa-500k-dense*.jsonl")))
    for qa in qa_files:
        for line in open(qa, encoding="utf-8"):
            r = json.loads(line)
            if r.get("answer_ids"):
                toks.extend(r["answer_ids"])
                srcs.append((os.path.basename(qa), r.get("q"), len(r["answer_ids"])))
    for tag in ("dflash2-taps-think", "dflash2-taps-t06"):
        for p in sorted(glob.glob(os.path.join(WT, "results", "raw", tag, "q*.ids"))):
            ids = read_ids(p)
            toks.extend(ids)
            srcs.append((tag, os.path.basename(p), len(ids)))

    cnt = Counter(toks)
    total = len(toks)
    blocks = Counter()
    for t, c in cnt.items():
        blocks[t // BLOCK] += c
    n_blocks = (VOCAB + BLOCK - 1) // BLOCK

    print("sample tokens %d, distinct %d, sources %d, blocks %d/%d"
          % (total, len(cnt), len(srcs), len(blocks), n_blocks), flush=True)
    out = {"sample_tokens": total, "distinct": len(cnt), "block": BLOCK,
           "sources": srcs, "coverage": []}

    for budget in (8192, 16384, 32768, 65536):
        nb = budget // BLOCK
        top = blocks.most_common(nb)
        cov = sum(c for _, c in top)
        hot = sorted(b for b, _ in top)
        ids = [b * BLOCK + i for b in hot for i in range(BLOCK) if b * BLOCK + i < VOCAB]
        # oracle: the same number of individual tokens, not whole blocks
        oracle = sum(c for _, c in cnt.most_common(len(ids)))
        row = {"budget": budget, "blocks": len(hot), "hot_ids": len(ids),
               "coverage": cov / total, "oracle": oracle / total,
               "empty_blocks": sum(1 for b in hot if blocks[b] == 0)}
        out["coverage"].append(row)
        print("budget %6d  blocks %4d  hot_ids %6d  coverage %.5f  oracle %.5f  empty %d"
              % (budget, len(hot), len(ids), row["coverage"], row["oracle"],
                 row["empty_blocks"]), flush=True)
        with open(os.path.join(OUT, "hot_%d.ids" % budget), "wb") as f:
            f.write(struct.pack("<%dI" % len(ids), *ids))
        with open(os.path.join(OUT, "hot_%d.blocks" % budget), "w") as f:
            f.write("\n".join(str(b) for b in hot) + "\n")

    json.dump(out, open(os.path.join(OUT, "coverage.json"), "w"), indent=1)
    # top individual tokens, for a token-level variant
    top_tok = cnt.most_common(65536)
    with open(os.path.join(OUT, "hot_tokens_65536.ids"), "wb") as f:
        f.write(struct.pack("<%dI" % len(top_tok), *[t for t, _ in top_tok]))
    # frequency dump for the record
    with open(os.path.join(OUT, "freq.tsv"), "w") as f:
        for t, c in cnt.most_common():
            f.write("%d\t%d\n" % (t, c))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
