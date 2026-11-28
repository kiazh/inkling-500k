#!/usr/bin/env python3
"""Simulate the frequency-based n-gram selector (llama.cpp ngram-map-k4v style).

Fixed key length n. For the last n tokens, gather all earlier occurrences, count
the following m-grams (up to K tokens), and draft the most frequent value if it
has at least min_hits occurrences. This is exactly the selector the k4v impl uses,
idealized to unbounded values and full-context counting.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACE = ROOT / "research" / "spec-long" / "trace-128k"


def load():
    return (json.loads((TRACE / "prompt_ids.txt").read_text()),
            json.loads((TRACE / "generated_ids.json").read_text()))


def main():
    prompt, gen = load()

    out = []
    for K in (4, 8):
        for n in (2, 3, 4, 6, 8):
            for min_hits in (1, 2):
                seq = list(prompt)
                # per-n index: key -> list of starts
                maxn = 8
                idx = {n: {} for n in range(2, maxn + 1)}
                for j in range(len(seq)):
                    for nn in idx:
                        if j + nn <= len(seq):
                            idx[nn].setdefault(tuple(seq[j:j + nn]), []).append(j)
                rows = []
                for i in range(len(gen) - 1):
                    seq.append(gen[i])
                    C = len(seq)
                    for nn in idx:
                        j = C - nn
                        if j >= 0:
                            idx[nn].setdefault(tuple(seq[j:C]), []).append(j)
                    key = tuple(seq[C - n:C])
                    cands = [j for j in idx[n].get(key, []) if j < C - n]
                    counts = Counter()
                    for j in cands:
                        avail = C - (j + n)
                        if avail < 1:
                            continue
                        counts[tuple(seq[j + n:j + n + min(K, avail)])] += 1
                    draft = []
                    if counts:
                        value, cnt = counts.most_common(1)[0]
                        if cnt >= min_hits:
                            draft = list(value)
                    actual = gen[i + 1:i + 1 + len(draft)]
                    acc = 0
                    for a, b in zip(draft, actual):
                        if a != b:
                            break
                        acc += 1
                    rows.append({"i": i, "draft": len(draft), "acc": acc, "occ": len(cands)})
                fired = [r for r in rows if r["draft"]]
                acc_f = sum(r["acc"] for r in fired)
                res = {
                    "K": K, "n": n, "min_hits": min_hits, "steps": len(rows),
                    "fire_rate": round(len(fired) / len(rows), 4),
                    "mean_acc_per_pass": round(1 + acc_f / len(fired), 4) if fired else 1.0,
                    "mean_acc_all_steps": round(1 + acc_f / len(rows), 4),
                    "draft_accept_rate": round(acc_f / sum(r["draft"] for r in fired), 4) if fired else 0,
                    "hist_acc": {str(a): sum(1 for r in fired if r["acc"] == a) for a in range(K + 1)},
                }
                out.append(res)
                print(json.dumps(res))
    (TRACE / "freq_selector.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
