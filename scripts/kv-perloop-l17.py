"""Lean L17 cross-check: divergence + scalar per-visit cells on 64 qdump tokens.

Same instrument as kv-perloop-probe.py --stage loop, but 64 tokens and no
low-rank arms, so the peak is ~0.5 GB on a contended 16 GB box.
"""
import json
import os
import struct
import importlib.util

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("p", os.path.join(ROOT, "scripts/kv-perloop-probe.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

OUT = os.path.join(ROOT, "results/raw/kv-perloop")
Q, layers = p.load_qdump()
K, V = p.load_q4(17)
K = K[:, :16384].copy()
V = V[:, :16384].copy()
rng = np.random.default_rng(20261204)
tidx = np.sort(rng.choice(Q.shape[0], size=64, replace=False))
ev = tidx[1::2]
fit = tidx[0::2]
print(f"L17 lean: {len(tidx)} tokens, layers {layers}", flush=True)

# reference (decoded q4) and divergence
ref, top, ent = {}, {}, {}
for vi, sl in enumerate([2, 4, 6]):
    O = np.empty((len(tidx), 24, 128), np.float32)
    TP = np.empty((len(tidx), 24, 64), np.int32)
    H = np.empty((len(tidx), 24), np.float32)
    for kv in range(8):
        o, w = p.loop_attn(Q[tidx, sl, kv * 3:kv * 3 + 3, :], K[kv], V[kv])
        O[:, kv * 3:kv * 3 + 3, :] = o
        TP[:, kv * 3:kv * 3 + 3, :] = p.topk_idx(w).reshape(len(tidx), 3, 64)
        ww = np.clip(w, 1e-30, None)
        H[:, kv * 3:kv * 3 + 3] = (-(ww * np.log(ww)).sum(-1) / np.log(16384)).reshape(len(tidx), 3)
        del w, ww
    ref[vi], top[vi], ent[vi] = O, TP, float(H.mean())
    print(f"  visit {vi} entropy {ent[vi]:.4f}", flush=True)

div = {}
evpos = np.arange(len(tidx)) % 2 == 1
for vi in (1, 2):
    a, b = ref[0][evpos], ref[vi][evpos]
    cos = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-30)
    ov = np.empty(top[0].shape[:2], np.float32)
    for t in range(top[0].shape[0]):
        for h in range(top[0].shape[1]):
            ov[t, h] = len(np.intersect1d(top[0][t, h], top[vi][t, h])) / 64.0
    div[f"v{vi}_vs_v0"] = dict(cos_mean=float(cos.mean()),
                               cos_p10=float(np.quantile(cos, 0.10)),
                               top64_overlap=float(ov.mean()))
    print(f"  {vi} vs 0: cos {div[f'v{vi}_vs_v0']['cos_mean']:.4f} "
          f"top64 {div[f'v{vi}_vs_v0']['top64_overlap']:.3f}", flush=True)

base = {vi: ref[vi][evpos] for vi in range(3)}


def score(idxs, Kx, Vx, sl):
    O = np.empty((len(idxs), 24, 128), np.float32)
    for kv in range(8):
        o, _ = p.loop_attn(Q[idxs, sl, kv * 3:kv * 3 + 3, :], Kx[kv], Vx[kv])
        O[:, kv * 3:kv * 3 + 3, :] = o
    return O


def qcell(name, bits, X):
    return np.stack([p.q4_0(X[h]) if name == "q4" else p.q_block_sym(X[h], bits)
                     for h in range(8)])


arms = {}
for tag, bk, bv in (("Kq4/Vq4re", 4, 4), ("Kq4/Vq3", 4, 3), ("Kq4/Vq2", 4, 2),
                    ("Kq3/Vq4", 3, 4), ("Kq2/Vq4", 2, 4), ("Kq2/Vq2", 2, 2)):
    Kx = qcell(f"q{bk}", bk, K)
    Vx = qcell(f"q{bv}", bv, V)
    for vi in range(3):
        o = score(ev, Kx, Vx, [2, 4, 6][vi])
        e, c = p.errstats(o, base[vi])
        arms.setdefault(tag, {})[f"v{vi}"] = dict(all=p.pct(e), cos=float(c.mean()),
                                                  bK=p.qbytes(bk), bV=p.qbytes(bv))
        s = arms[tag][f"v{vi}"]["all"]
        print(f"  {tag:<10} v{vi} {p.qbytes(bk)+p.qbytes(bv):5.1f} B mean {s['mean']:6.3f} "
              f"p99 {s['p99']:6.2f} cos {c.mean():.6f}", flush=True)
    del Kx, Vx

json.dump(dict(divergence={"L17": div}, visits={"L17": arms},
               entropy={f"v{i}": ent[i] for i in range(3)}),
          open(os.path.join(OUT, "l17.json"), "w"), indent=1)
print("wrote l17.json", flush=True)
