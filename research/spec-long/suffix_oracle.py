#!/usr/bin/env python3
"""Offline oracle for training-free suffix/PLD drafts on a real greedy trace.

Given the exact prompt token ids and the 256 tokens the target greedily generated
at 128K, simulate a suffix draft that looks up the longest suffix of the context at
each step (up to MAXN tokens), takes the most recent earlier occurrence, and
drafts up to K tokens after it. Acceptance is the prefix match with the actual
greedy trajectory, which is exactly what a greedy verifier would accept.

This is an upper bound for any n-gram / suffix / prompt-lookup drafter on this
trace: it has the whole 129K-token prompt + output in its index and pays zero
draft cost.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACE = ROOT / "research" / "spec-long" / "trace-128k"

KEY_LENGTHS = [32, 24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2]
MAXN = KEY_LENGTHS[0]


def load() -> tuple[list[int], list[int]]:
    prompt = json.loads((TRACE / "prompt_ids.txt").read_text())
    gen = json.loads((TRACE / "generated_ids.json").read_text())
    return prompt, gen


def build_index(seq: list[int]) -> dict[int, dict[tuple, list[int]]]:
    index = {n: {} for n in KEY_LENGTHS}
    for j in range(len(seq)):
        add_start(index, seq, j)
    return index


def add_start(index, seq, j):
    C = len(seq)
    for n in KEY_LENGTHS:
        if j + n <= C:
            index[n].setdefault(tuple(seq[j:j + n]), []).append(j)


def add_new_token(index, seq):
    """Index every n-gram that ends at the new last token."""
    C = len(seq)
    for n in KEY_LENGTHS:
        j = C - n
        if j >= 0:
            index[n].setdefault(tuple(seq[j:C]), []).append(j)


def most_recent(index, n, key, before_start):
    lst = index[n].get(key)
    if not lst:
        return None
    lo, hi = 0, len(lst)
    while lo < hi:
        mid = (lo + hi) // 2
        if lst[mid] < before_start:
            lo = mid + 1
        else:
            hi = mid
    return lst[lo - 1] if lo > 0 else None


def simulate(prompt, gen, K, min_n):
    seq = list(prompt)
    index = build_index(seq)
    rows = []
    for i in range(len(gen) - K):
        seq.append(gen[i])
        add_new_token(index, seq)
        C = len(seq)

        drafted = []
        matched_n = 0
        for n in KEY_LENGTHS:
            if n < min_n or n > C - 1:
                continue
            key = tuple(seq[C - n:C])
            j = most_recent(index, n, key, C - n)
            if j is None:
                continue
            avail = C - (j + n)
            if avail < 1:
                continue
            drafted = seq[j + n:j + n + min(K, avail)]
            matched_n = n
            break

        actual = gen[i + 1:i + 1 + len(drafted)]
        acc = 0
        for a, b in zip(drafted, actual):
            if a != b:
                break
            acc += 1
        rows.append({"i": i, "draft": len(drafted), "match_n": matched_n, "acc": acc})

    return rows


def summarize(rows, K):
    fired = [r for r in rows if r["draft"] > 0]
    acc_fired = sum(r["acc"] for r in fired)
    acc_all = sum(r["acc"] for r in rows)
    n = len(rows)
    return {
        "K": K,
        "steps": n,
        "fire_rate": round(len(fired) / n, 4),
        "mean_acc_per_pass": round(1.0 + acc_fired / len(fired), 4) if fired else 1.0,
        "mean_acc_all_steps": round(1.0 + acc_all / n, 4),
        "draft_token_accept_rate": round(acc_fired / sum(r["draft"] for r in fired), 4) if fired else 0.0,
        "hist_acc": {str(a): sum(1 for r in fired if r["acc"] == a) for a in range(K + 1)},
        "hist_match_n": {str(m): sum(1 for r in fired if r["match_n"] == m) for m in sorted({r["match_n"] for r in fired})},
    }


def main():
    prompt, gen = load()
    print(f"prompt={len(prompt)} gen={len(gen)}")
    out = []
    for K in (4, 6, 8, 12, 16):
        for min_n in (2, 3, 4, 6, 8):
            rows = simulate(prompt, gen, K, min_n)
            s = summarize(rows, K)
            s["min_n"] = min_n
            out.append(s)
            print(json.dumps(s))
    (TRACE / "suffix_oracle.json").write_text(json.dumps(out, indent=2))
    rows = simulate(prompt, gen, 8, 3)
    (TRACE / "suffix_rows_k8_n3.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
