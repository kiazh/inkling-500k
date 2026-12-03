#!/usr/bin/env python3
"""Given the same real 16K queries, how different is the attention output when
the K/V comes from q16d2 (v2 prefill) instead of q16d3 (old kernel)? CPU only.

The Q rows are the engine's own post-clip Q from `qdump-16k-q16d1.bin`
(8 slots, 24 heads, 3,863 answer-token rows). q16d1 and q16d3 are byte-identical
checkpoints (quality_kernel_ab.py), so q16d1's Q is the old arm's Q.

For each of the 8 dumped slots the replay uses the far 15,360 keys, where the
engine's relative bias is exactly 0, so no bias table is needed and the result is
exact for that range. The last 1,024 keys (the bias window) are excluded from
both arms; the comparison is therefore a lower bound on the full output
difference.

Outputs results/raw/quality-500k/attn_replay_16k.{json,txt}.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality_kernel_ab import Slot, deq  # noqa: E402

OUT = "results/raw/quality-500k"
QDUMP = "results/raw/sel-fit/qdump-16k-q16d1.bin"
HD = 128
NKV = 8
NQ = 128
FAR = 16384 - 1024
TAU = 1.0 + 0.1 * np.log(16384 / 8192.0)
SLOT_LAYER = [5, 11, 17, 11, 17, 11, 17, 23]
SCALE = np.float32(1.0 / np.sqrt(HD)) * np.float32(TAU)


def load_q(path):
    b = open(path, "rb").read()
    assert b[0:8] == b"QDMP1\x00\x00\x00"
    g = lambda i: int.from_bytes(b[8 + i * 4:12 + i * 4], "little")
    n_slots, nh, hd, n_tok = g(0), g(1), g(2), g(3)
    layers = [int.from_bytes(b[24 + i * 4:28 + i * 4], "little") for i in range(n_slots)]
    ho = 24 + n_slots * 4
    d = np.frombuffer(b[ho:], dtype=np.float32).reshape(n_tok, n_slots, nh, hd)
    return d, layers


def kv(slot, n):
    k = deq(np.array(slot.plane("k")[:, :n]))   # [kv,n,128]
    v = deq(np.array(slot.plane("v")[:, :n]))
    return k.astype(np.float32), v.astype(np.float32)


def out_and_scores(q, K, V):
    """q [24,128] -> (out [24,128], S [24,n]) for the far keys."""
    S = np.empty((24, K.shape[1]), dtype=np.float32)
    for kvh in range(NKV):
        S[kvh * 3:kvh * 3 + 3] = (q[kvh * 3:kvh * 3 + 3] @ K[kvh].T) * SCALE
    m = S.max(1, keepdims=True)
    e = np.exp(S - m)
    z = e.sum(1, keepdims=True)
    out = np.empty((24, HD), dtype=np.float64)
    for kvh in range(NKV):
        out[kvh * 3:kvh * 3 + 3] = (e[kvh * 3:kvh * 3 + 3] @ V[kvh]) / z[kvh * 3:kvh * 3 + 3]
    return out, S


def main():
    qd, layers = load_q(QDUMP)
    n_tok = qd.shape[0]
    qidx = np.linspace(0, n_tok - 1, NQ).astype(np.int64)
    rep = {"qdump": QDUMP, "n_queries": NQ, "keys": FAR, "tau": TAU,
           "slots": [], "layers": layers}
    for s in range(8):
        layer = SLOT_LAYER[s]
        a = Slot("q16d2", layer)
        b = Slot("q16d3", layer)
        n = min(FAR, a.n, b.n)
        Ka, Va = kv(a, n)
        Kb, Vb = kv(b, n)
        out_a = np.zeros((NQ, 24, HD))
        out_b = np.zeros((NQ, 24, HD))
        dmax, dstd = [], []
        for qi, tok in enumerate(qidx):
            q = qd[tok, s].astype(np.float32)
            oa, Sa = out_and_scores(q, Ka, Va)
            ob, Sb = out_and_scores(q, Kb, Vb)
            out_a[qi], out_b[qi] = oa, ob
            d = Sa[:, :2048] - Sb[:, :2048]
            dmax.append(float(np.abs(d).max()))
            dstd.append(float(d.std()))
        na = np.linalg.norm(out_a, axis=-1)
        d = out_a - out_b
        rel = np.linalg.norm(d, axis=-1) / np.maximum(na, 1e-12)
        cos = (out_a * out_b).sum(-1) / np.maximum(
            np.linalg.norm(out_a, axis=-1) * np.linalg.norm(out_b, axis=-1), 1e-12)
        rep["slots"].append({
            "slot": s, "layer": layer, "keys": int(n),
            "out_rel_mean_pct": float(100 * rel.mean()),
            "out_rel_p95_pct": float(100 * np.percentile(rel, 95)),
            "out_cos_mean": float(cos.mean()), "out_cos_min": float(cos.min()),
            "max_abs_out": float(np.abs(d).max()),
            "score_delta_absmax_median": float(np.median(dmax)),
            "score_delta_std_median": float(np.median(dstd)),
        })
        print(f"slot {s} (layer {layer}): rel {100*rel.mean():.3f}% "
              f"cos {cos.mean():.6f} dscore_std {np.median(dstd):.4f}")

    json.dump(rep, open(f"{OUT}/attn_replay_16k.json", "w"), indent=2)
    lines = ["16K attention replay: q16d2 (v2) vs q16d3 (old) K/V, same Q",
             f"{NQ} queries, {FAR} far keys, tau {TAU:.4f}", "",
             f"{'slot':>4} {'layer':>5} {'rel%':>7} {'p95%':>7} {'cos':>9} "
             f"{'cosmin':>8} {'maxabs':>8} {'dscore_max':>10} {'dscore_std':>10}"]
    for r in rep["slots"]:
        lines.append(f"{r['slot']:>4} {r['layer']:>5} {r['out_rel_mean_pct']:>7.3f} "
                     f"{r['out_rel_p95_pct']:>7.3f} {r['out_cos_mean']:>9.6f} "
                     f"{r['out_cos_min']:>8.6f} {r['max_abs_out']:>8.5f} "
                     f"{r['score_delta_absmax_median']:>10.4f} "
                     f"{r['score_delta_std_median']:>10.4f}")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/attn_replay_16k.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
