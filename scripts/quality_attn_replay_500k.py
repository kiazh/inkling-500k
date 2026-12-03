#!/usr/bin/env python3
"""Same-query attention replay at 500K: c30 (v2) vs srv30 (old) K/V, CPU only.

The Q rows are the engine's own post-clip Q from `qdump-500k-c30.bin` (slots
[5,11,17,11,17,11,17,23], 6,549 answer-token rows). srv30 and c30 are the two
complete 500K prefills. The replay holds Q fixed and swaps only K/V, so it
measures the KV-induced output difference, not the trajectory difference.

Far keys only (the last 1,024 are the relative-bias window and are excluded),
so the engine's bias is exactly 0 and no bias table is needed. Online softmax
is accumulated in 128K-key chunks.

Outputs results/raw/quality-500k/attn_replay_500k.{json,txt}.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality_kernel_ab import Slot, deq  # noqa: E402

OUT = "results/raw/quality-500k"
QDUMP = "results/raw/sel-fit/qdump-500k-c30.bin"
HD = 128
NKV = 8
NQ = 4
CHUNK = 1 << 17
TAU = 1.0 + 0.1 * np.log(500_000 / 8192.0)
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


def attn(q, sa, sb, far):
    """q [24,128]; slots a,b -> (out_a [24,128], out_b, max|dS|)."""
    ka = sa.plane("k")
    kb = sb.plane("k")
    va = sa.plane("v")
    vb = sb.plane("v")
    oa = np.zeros((24, HD))
    ob = np.zeros((24, HD))
    ma = np.full(24, -np.inf)
    mb = np.full(24, -np.inf)
    za = np.zeros(24)
    zb = np.zeros(24)
    dmax = 0.0
    for lo in range(0, far, CHUNK):
        hi = min(lo + CHUNK, far)
        for kv in range(NKV):
            Ka = deq(np.array(ka[kv, lo:hi])).astype(np.float32)
            Kb = deq(np.array(kb[kv, lo:hi])).astype(np.float32)
            Va = deq(np.array(va[kv, lo:hi])).astype(np.float32)
            Vb = deq(np.array(vb[kv, lo:hi])).astype(np.float32)
            A = (q[kv * 3:kv * 3 + 3] @ Ka.T) * SCALE
            B = (q[kv * 3:kv * 3 + 3] @ Kb.T) * SCALE
            if lo == 0:
                dmax = float(np.abs(A - B).max())
            for j in range(3):
                h = kv * 3 + j
                for S, m_, z_, o_ in ((A[j], ma, za, oa), (B[j], mb, zb, ob)):
                    cm = float(S.max())
                    nm = max(m_[h], cm)
                    corr = np.exp(m_[h] - nm)
                    w = np.exp(S - nm)
                    o_[h] = o_[h] * corr + w @ (Va if o_ is oa else Vb)[:, :]
                    z_[h] = z_[h] * corr + float(w.sum())
                    m_[h] = nm
    for j in range(24):
        oa[j] /= za[j]
        ob[j] /= zb[j]
    return oa, ob, dmax


def main():
    qd, layers = load_q(QDUMP)
    qidx = np.linspace(0, qd.shape[0] - 1, NQ).astype(np.int64)
    rep = {"qdump": QDUMP, "n_queries": NQ, "tau": TAU,
           "layers": layers, "slots": []}
    for s in (2, 7):
        layer = SLOT_LAYER[s]
        a = Slot("c30", layer)
        b = Slot("srv30", layer)
        far = min(a.n, b.n) - 1024
        oa = np.zeros((NQ, 24, HD))
        ob = np.zeros((NQ, 24, HD))
        dmax = []
        for qi, tok in enumerate(qidx):
            q = qd[tok, s].astype(np.float32)
            o1, o2, dm = attn(q, a, b, far)
            oa[qi], ob[qi] = o1, o2
            dmax.append(dm)
        na = np.linalg.norm(oa, axis=-1)
        d = oa - ob
        rel = np.linalg.norm(d, axis=-1) / np.maximum(na, 1e-12)
        cos = (oa * ob).sum(-1) / np.maximum(
            np.linalg.norm(oa, axis=-1) * np.linalg.norm(ob, axis=-1), 1e-12)
        rep["slots"].append({
            "slot": s, "layer": layer, "keys": int(far),
            "out_rel_mean_pct": float(100 * rel.mean()),
            "out_rel_p95_pct": float(100 * np.percentile(rel, 95)),
            "out_cos_mean": float(cos.mean()), "out_cos_min": float(cos.min()),
            "score_delta_absmax_median": float(np.median(dmax)),
        })
        print(f"slot {s} layer {layer}: rel {100*rel.mean():.3f}% "
              f"cos {cos.mean():.6f} dSmax {np.median(dmax):.3f}")

    json.dump(rep, open(f"{OUT}/attn_replay_500k.json", "w"), indent=2)
    lines = ["500K attention replay: c30 (v2) vs srv30 (old) K/V, same Q",
             f"{NQ} queries, {far} far keys, tau {TAU:.4f}", "",
             f"{'slot':>4} {'layer':>5} {'rel%':>7} {'p95%':>7} {'cos':>10} {'cosmin':>9} {'dSmax':>7}"]
    for r in rep["slots"]:
        lines.append(f"{r['slot']:>4} {r['layer']:>5} {r['out_rel_mean_pct']:>7.3f} "
                     f"{r['out_rel_p95_pct']:>7.3f} {r['out_cos_mean']:>10.6f} "
                     f"{r['out_cos_min']:>9.6f} {r['score_delta_absmax_median']:>7.3f}")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/attn_replay_500k.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
