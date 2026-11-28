#!/usr/bin/env python3
"""Cheating upper bound: at each step, scan every suffix-key occurrence and keep
the candidate draft with the longest accepted prefix against the real trace.

No implementable suffix drafter can beat this on this trace. If it is below 2,
training-free suffix/PLD/token-recycling drafts cannot reach the 2-token gate here.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACE = ROOT / "research" / "spec-long" / "trace-128k"
KEY_LENGTHS = [32, 24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2]


def load():
    return (json.loads((TRACE / "prompt_ids.txt").read_text()),
            json.loads((TRACE / "generated_ids.json").read_text()))


def build(seq):
    idx = {n: {} for n in KEY_LENGTHS}
    for j in range(len(seq)):
        add(idx, seq, j)
    return idx


def add(idx, seq, j):
    C = len(seq)
    for n in KEY_LENGTHS:
        if j + n <= C:
            idx[n].setdefault(tuple(seq[j:j + n]), []).append(j)


def add_new(idx, seq):
    C = len(seq)
    for n in KEY_LENGTHS:
        j = C - n
        if j >= 0:
            idx[n].setdefault(tuple(seq[j:C]), []).append(j)


def best_accept(draft, actual):
    a = 0
    for x, y in zip(draft, actual):
        if x != y:
            break
        a += 1
    return a


def main():
    prompt, gen = load()
    seq = list(prompt)
    idx = build(seq)
    K = 8
    rows = []
    for i in range(len(gen) - 1):
        seq.append(gen[i])
        add_new(idx, seq)
        C = len(seq)
        actual = gen[i + 1:i + 1 + K]
        best = {"acc": 0, "draft": 0, "n": 0, "j": -1, "n_cands": 0}
        for n in KEY_LENGTHS:
            if n > C - 1:
                continue
            key = tuple(seq[C - n:C])
            cands = idx[n].get(key, [])
            for j in cands:
                if j >= C - n:      # current occurrence
                    continue
                avail = C - (j + n)
                if avail < 1:
                    continue
                draft = seq[j + n:j + n + min(K, avail)]
                acc = best_accept(draft, actual)
                best["n_cands"] += 1
                if acc > best["acc"]:
                    best = {"acc": acc, "draft": len(draft), "n": n, "j": j,
                            "n_cands": best["n_cands"]}
        rows.append({"i": i, **best})

    fired = [r for r in rows if r["draft"] > 0]
    n = len(rows)
    acc_fired = sum(r["acc"] for r in fired)
    out = {
        "K": K,
        "steps": n,
        "fire_rate": round(len(fired) / n, 4),
        "cheat_mean_acc_per_pass": round(1 + acc_fired / len(fired), 4),
        "cheat_mean_acc_all_steps": round(1 + acc_fired / n, 4),
        "cheat_draft_accept_rate": round(acc_fired / sum(r["draft"] for r in fired), 4),
        "hist_acc": {str(a): sum(1 for r in fired if r["acc"] == a) for a in range(K + 1)},
        "hist_n": {str(x): sum(1 for r in fired if r["n"] == x) for x in sorted({r["n"] for r in fired})},
    }
    print(json.dumps(out, indent=2))
    (TRACE / "suffix_cheat_ceiling_k8.json").write_text(json.dumps(out, indent=2))
    (TRACE / "suffix_cheat_rows_k8.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
