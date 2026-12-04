#!/usr/bin/env python3
"""Acceptance impact of pruning the draft LM head to a hot vocabulary set.

Loads the teacher-forced MTP q logits (7 rows x 200058 f32 per anchor) and the
target T=0.6 logits, then for each hot set (hot_<N>.ids, 256-blocks):
  * emitted-token coverage (target token in hot),
  * draft argmax in hot, and hot-argmax == full-argmax,
  * greedy accepted tokens identical,
  * exact-rejection A(k) with q renormalized over the hot rows (cold q=0).
The output law of the rejection rule is still p; only the proposal changes.
"""
import glob
import json
import math
import os
import struct

import numpy as np

VOCAB = 200058
TEMP = 0.6
ROOT = r"C:\Users\kiash\inkling-500k-wt\taps\results\raw"
DIR = os.path.join(ROOT, "dflash2-t06-logits")
QDIR = os.path.join(ROOT, "dflash2-t06-qlog")
HOT = r"C:\Users\kiash\inkling-500k\results\raw\vocab-cover"


def read_meta(p):
    s = open(p).read().split()
    d = dict(zip(s[0::2], s[1::2]))
    return int(d["qlen"]), int(d["ctx"])


def positions(qlen, n, stride=2):
    out = []
    s = qlen
    while s + 7 <= n:
        k = s - qlen
        if not (25 <= k <= 33):
            out.append(s)
        s += stride
    return out


def softmax_t(x):
    m = float(x.max())
    e = np.exp((x.astype(np.float64) - m) / TEMP)
    return e / e.sum()


def load_hot(budget):
    ids = np.fromfile(os.path.join(HOT, "hot_%d.ids" % budget), dtype=np.uint32).astype(np.int64)
    mask = np.zeros(VOCAB, dtype=bool)
    mask[ids] = True
    return ids, mask


def main():
    budgets = [8192, 16384, 32768, 65536]
    hots = {b: load_hot(b) for b in budgets}
    # accumulate per budget
    stats = {b: {"a": [], "am_in": 0, "am_same": 0, "tok_hot": 0,
                 "gacc_full": 0, "gacc_hot": 0, "gacc_same": 0, "n": 0} for b in budgets}
    before_a = []
    qs = sorted(glob.glob(os.path.join(QDIR, "q*.qlogits")))
    for qp in qs:
        stem = os.path.basename(qp)[:3]
        meta = os.path.join(DIR, stem + ".meta")
        if not os.path.exists(meta):
            continue
        qlen, ctx = read_meta(meta)
        ids = np.fromfile(os.path.join(DIR, stem + ".ids"), dtype=np.uint32)
        pos = positions(qlen, len(ids))
        logits = np.memmap(os.path.join(DIR, stem + ".logits"), dtype=np.float32,
                           mode="r").reshape(-1, VOCAB)
        ql = np.memmap(qp, dtype=np.float32, mode="r").reshape(-1, 7, VOCAB)
        if ql.shape[0] != len(pos):
            print("skip", stem, ql.shape[0], len(pos))
            continue
        for pi, s in enumerate(pos):
            for i in range(7):
                p = softmax_t(np.asarray(logits[s + i]))
                q = softmax_t(np.asarray(ql[pi, i]))
                tv = 0.5 * np.abs(p - q).sum()
                before_a.append(1.0 - tv)
                am = int(np.argmax(q))
                tok = int(ids[s + i])
                for b in budgets:
                    _, mask = hots[b]
                    st = stats[b]
                    qh = q.copy()
                    qh[~mask] = 0.0
                    z = qh.sum()
                    if z > 0:
                        qh /= z
                    tvh = 0.5 * (np.abs(p - qh).sum() + p[~mask].sum())
                    st["a"].append(1.0 - tvh)
                    st["n"] += 1
                    st["am_in"] += int(mask[am])
                    amh = int(np.argmax(qh))
                    st["am_same"] += int(amh == am)
                    st["tok_hot"] += int(mask[tok])
                    st["gacc_full"] += int(am == tok)
                    st["gacc_hot"] += int(amh == tok)
                    st["gacc_same"] += int(amh == am and am == tok)
        print(stem, "done", flush=True)

    a0 = np.array(before_a)
    print("\nbaseline positions", len(a0), "a mean %.4f" % a0.mean())
    base_A = {}
    for k in (4, 8):
        aa = 1.0
        ss = 0.0
        for i in range(k - 1):
            aa *= a0.mean()  # placeholder; per-position A below is better
        # per-position A using the same slot a per position is not stored; use mean a table
    # recompute per-position A from per-position slot list is needed: store separately
    # (the loop above flattened slots; report mean-a A as the aggregate estimate)
    print("\nbudget  blocks  tok     cov_emit  argmax_in  argmax_same  gacc_full  gacc_hot  gacc_ident  A4      A8")
    for b in budgets:
        st = stats[b]
        a = np.array(st["a"]).reshape(-1, 7)
        n = a.shape[0]
        A = {}
        for k in (4, 8):
            v = np.ones(n)
            for i in range(k - 1):
                v = v * a[:, i]
                A[k] = A.get(k, 0) + v
        # A = 1 + sum of prefix products
        for k in (4, 8):
            A[k] = 1.0 + A[k].mean()
        blocks = len(np.fromfile(os.path.join(HOT, "hot_%d.blocks" % b), dtype=np.int64))
        print("%6d  %5d  %6d  %.5f   %.5f    %.5f      %.5f   %.5f    %.5f   %.4f  %.4f"
              % (b, blocks, int(round(b / 256.0 * 256)), st["tok_hot"] / st["n"],
                 st["am_in"] / st["n"], st["am_same"] / st["n"],
                 st["gacc_full"] / st["n"], st["gacc_hot"] / st["n"],
                 st["gacc_same"] / st["n"], A[4], A[8]))
    # baseline A on the same flattening
    a0 = a0.reshape(-1, 7)
    for k in (4, 8):
        v = np.ones(a0.shape[0])
        acc = 0.0
        for i in range(k - 1):
            v = v * a0[:, i]
            acc += v.mean()
        print("baseline A%d = %.4f" % (k, 1.0 + acc))


if __name__ == "__main__":
    raise SystemExit(main())
