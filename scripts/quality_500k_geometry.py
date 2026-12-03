#!/usr/bin/env python3
"""Real 500K attention geometry from the engine's own Q and the c30 K plane.

Question: at 500K, is the q4 K error (score std 0.2723 measured at 16K) large
relative to the top-1 margin, and where does the top-1 key actually sit?

Inputs (CPU only, read-only):
  results/raw/sel-fit/qdump-500k-c30.bin      QDMP1, post-clip Q, 8 slots
  results/raw/prefill-chain/kv48-c30-s23.bin  q4 K, layer 23 (last global visit)
  results/raw/prefill-chain/kv48-c30-s05.bin  q4 K, layer 5  (first global visit)

Q slot 7 is layer 23, slot 0 is layer 5 (header layers [5,11,17,11,17,11,17,23]).
The dump's positions are >= 499,995, so every doc key is visible and tau is
1.4111-1.4114; use tau(500000). Keys with d < 1024 are excluded because their
relative bias is not available for both layers; over the far 498,971 keys the
engine's bias is exactly 0, so the geometry there is exact.

For each query/head this computes over the far keys:
  top-1 score and top-1 margin (gap to #2), softmax top-1 p, entropy, top-10
  mass, the position of the top-1 key, and the number of keys within 1x and 2x
  the measured q4 score error of the top (direct q4-flip headroom counts).

    .\\.venv-scraper\\Scripts\\python.exe scripts/quality_500k_geometry.py
"""
import json
import os
import struct
import sys

import numpy as np

OUT = "results/raw/quality-500k"
QDUMP = "results/raw/sel-fit/qdump-500k-c30.bin"
KDIR = "results/raw/prefill-chain"
HD = 128
NKV = 8
TAU = 1.0 + 0.1 * np.log(500_000 / 8192.0)
Q4_ERR_STD = 0.2723          # measured, results/raw/qk-cap/kv_error.txt
CHUNK = 1 << 15
TOPK = 16
NQ = 64


def load_q(path, slot):
    b = open(path, "rb").read()
    assert b[0:8] == b"QDMP1\x00\x00\x00", b[0:8]
    g = lambda i: int.from_bytes(b[8 + i * 4:12 + i * 4], "little")
    n_slots, nh, hd, n_tok = g(0), g(1), g(2), g(3)
    layers = [int.from_bytes(b[24 + i * 4:28 + i * 4], "little") for i in range(n_slots)]
    ho = 24 + n_slots * 4
    d = np.frombuffer(b[ho:], dtype=np.float32).reshape(n_tok, n_slots, nh, hd)
    return d[:, slot], layers


class KPlane:
    def __init__(self, path, which="k"):
        b = open(path, "rb").read(32)
        total = struct.unpack_from("<Q", b, 8)[0]
        for hist in (79872, 0):
            if (total - hist) % (2 * NKV * 80) == 0:
                n = (total - hist) // (2 * NKV * 80)
                if 32 + 2 * NKV * n * 80 + hist == os.path.getsize(path):
                    break
        self.n = n
        off = 32 + (0 if which == "k" else NKV * n * 80)
        self.a = np.memmap(path, dtype=np.uint8, mode="r",
                           offset=off, shape=(NKV, n, 4, 20))

    def deq_range(self, head, lo, hi):
        rows = np.array(self.a[head, lo:hi])
        d = rows[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
        qs = rows[..., 2:18]
        out = np.empty((hi - lo, 4, 32), dtype=np.float32)
        out[..., 0:16] = (qs & 0x0F).astype(np.float32)
        out[..., 16:32] = (qs >> 4).astype(np.float32)
        return ((out - 8.0) * d[..., None]).reshape(hi - lo, HD)


def geom(q, kp, far):
    """q [nq,24,128]; returns per (query, head) dict of arrays."""
    nq = q.shape[0]
    m = np.full((nq, 24), -np.inf)
    Z = np.zeros((nq, 24))
    bs = np.full((nq, 24, TOPK), -np.inf, dtype=np.float32)
    bi = np.zeros((nq, 24, TOPK), dtype=np.int64)
    scale = np.float32(1.0 / np.sqrt(HD)) * np.float32(TAU)
    for lo in range(0, far, CHUNK):
        hi = min(lo + CHUNK, far)
        for kv in range(NKV):
            kb = kp.deq_range(kv, lo, hi)                     # [n,128]
            s = (q[:, kv * 3:kv * 3 + 3] @ kb.T) * scale      # [nq,3,n]
            for j in range(3):
                h = kv * 3 + j
                sj = s[:, j]                                  # [nq,n]
                cm = sj.max(1)
                nm = np.maximum(m[:, h], cm)
                Z[:, h] = Z[:, h] * np.exp(m[:, h] - nm) + np.exp(sj - nm[:, None]).sum(1)
                m[:, h] = nm
                kk = min(TOPK, hi - lo)
                part = np.argpartition(-sj, kk - 1, axis=1)[:, :kk]
                vals = np.take_along_axis(sj, part, 1)
                cs = np.concatenate([bs[:, h], vals], 1)
                ci = np.concatenate([bi[:, h], part + lo], 1)
                o = np.argsort(-cs, 1)[:, :TOPK]
                bs[:, h] = np.take_along_axis(cs, o, 1)
                bi[:, h] = np.take_along_axis(ci, o, 1)
    return m, Z, bs, bi


def counts(q, kp, far, s1):
    """count keys with s > s1 - e and s > s1 - 2e for each (query,head)."""
    nq = q.shape[0]
    c1 = np.zeros((nq, 24), np.int64)
    c2 = np.zeros((nq, 24), np.int64)
    scale = np.float32(1.0 / np.sqrt(HD)) * np.float32(TAU)
    for lo in range(0, far, CHUNK):
        hi = min(lo + CHUNK, far)
        for kv in range(NKV):
            kb = kp.deq_range(kv, lo, hi)
            s = (q[:, kv * 3:kv * 3 + 3] @ kb.T) * scale
            for j in range(3):
                h = kv * 3 + j
                sj = s[:, j]
                thr = (s1[:, h] - Q4_ERR_STD)[:, None]
                c1[:, h] += (sj > thr).sum(1)
                c2[:, h] += (sj > (s1[:, h] - 2 * Q4_ERR_STD)[:, None]).sum(1)
    return c1, c2


def main():
    os.makedirs(OUT, exist_ok=True)
    qd, layers = load_q(QDUMP, 7)
    n_tok = qd.shape[0]
    qidx = np.linspace(0, n_tok - 1, NQ).astype(np.int64)
    q = np.ascontiguousarray(qd[qidx].astype(np.float32))
    rep = {"qdump": QDUMP, "q_slot": 7, "q_layer": layers[7], "n_tok": int(n_tok),
           "n_queries": int(NQ), "tau": float(TAU), "q4_err_std": Q4_ERR_STD,
           "layers": layers}

    for layer, slot in ((23, 23), (5, 5)):
        kp = KPlane(f"{KDIR}/kv48-c30-s{slot:02}.bin")
        far = kp.n - 1024
        m, Z, bs, bi = geom(q, kp, far)
        s1 = bs[:, :, 0].astype(np.float64)
        c1, c2 = counts(q, kp, far, s1)
        out = {}
        for h in range(24):
            gap = (bs[:, h, 0] - bs[:, h, 1]).astype(np.float64)
            p1 = np.exp(s1[:, h] - m[:, h]) / Z[:, h]
            w = np.exp(bs[:, h].astype(np.float64) - m[:, h, None]) / Z[:, h, None]
            H = -(w * np.log(w + 1e-30)).sum(1)
            pos = bi[:, h, 0]
            nb = far // 16384 + 1
            out[f"h{h:02d}"] = {
                "gap_med": float(np.median(gap)),
                "gap_p10": float(np.percentile(gap, 10)),
                "gap_p01": float(np.percentile(gap, 1)),
                "p1_mean": float(p1.mean()),
                "H_mean": float(H.mean()),
                "t10_mean": float(w[:, :10].sum(1).mean()),
                "flip_headroom_gap_lt_err": float((gap < Q4_ERR_STD).mean()),
                "within1_med": float(np.median(c1[:, h])),
                "within2_med": float(np.median(c2[:, h])),
                "pos_bucket_hist": np.bincount(pos // 16384, minlength=nb).tolist(),
                "pos_frac_first16k": float((pos < 16384).mean()),
                "pos_frac_last16k": float((pos >= far - 16384).mean()),
            }
        rep[f"layer{layer}"] = out
        print(f"layer {layer}: far {far}, done")

    json.dump(rep, open(f"{OUT}/attn_geometry.json", "w"), indent=2)
    lines = ["500K attention geometry, engine Q (qdump-500k-c30 slot 7/0) x c30 q4 K",
             f"{NQ} queries, far keys 498,971, tau {TAU:.4f}, q4 score err std {Q4_ERR_STD}", ""]
    for layer in (23, 5):
        lines.append(f"layer {layer}")
        lines.append(f"{'head':>4} {'gap_med':>8} {'gap_p10':>8} {'p1':>7} {'H':>6} "
                     f"{'t10':>6} {'flip<e':>7} {'within1':>8} {'first16k':>8} {'last16k':>8}")
        agg = []
        for h in range(24):
            r = rep[f"layer{layer}"][f"h{h:02d}"]
            agg.append([r["gap_med"], r["gap_p10"], r["p1_mean"], r["H_mean"],
                        r["t10_mean"], r["flip_headroom_gap_lt_err"],
                        r["pos_frac_first16k"], r["pos_frac_last16k"]])
            lines.append(f"{h:>4} {r['gap_med']:>8.3f} {r['gap_p10']:>8.3f} "
                         f"{r['p1_mean']:>7.4f} {r['H_mean']:>6.2f} {r['t10_mean']:>6.3f} "
                         f"{r['flip_headroom_gap_lt_err']:>7.3f} {r['within1_med']:>8.0f} "
                         f"{r['pos_frac_first16k']:>8.3f} {r['pos_frac_last16k']:>8.3f}")
        a = np.array(agg)
        lines.append(f"{'mean':>4} {a[:,0].mean():>8.3f} {a[:,1].mean():>8.3f} "
                     f"{a[:,2].mean():>7.4f} {a[:,3].mean():>6.2f} {a[:,4].mean():>6.3f} "
                     f"{a[:,5].mean():>7.3f} {'':>8} {a[:,6].mean():>8.3f} {a[:,7].mean():>8.3f}")
        lines.append("")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/attn_geometry.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
