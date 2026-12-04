"""Per-loop KV cells on the 16K dump.

Two instruments, one metric (relative attention-output error, mean/p90/p99/worst,
cos), CPU only.

A. Layer 5, f16 K/V + real bias/index/mask (results/raw/kv16-16k/dump, 96 queries,
   16,160 keys). This is the dump the 8.139/21.374/42.990 q4 gate was measured on,
   so the absolute gate is testable here.
B. Layers 11 and 17, the loop visits' own queries from
   results/raw/sel-fit/qdump-16k-q16d1.bin (slots [5,11,17,11,17,11,17,23]) against
   the q16d3 q4 K/V rows (kv48-q16d3-s11.bin / s17.bin, 80 B rows, 16,384 doc keys).
   The qdump has no bias/mask; this is a stated proxy, the same one k9-apply used
   for layers 11/17/23 ("qdump+q4 softmax^2 proxy" [A]).

Cells
  K q4 (72 B), K q3 (56 B), K q2 (40 B), K rank-r (2r B)
  V q4 (72 B), V q3 (56 B), V q2 (40 B), V rank-r (2r B)
  rank-r is a fitted per-visit projection: P = top-r eigenvectors of
    K: A = K^T S_q K   (score-error metric)
    V: C = sum_q o_q o_q^T  (output-error metric)
  K_hat = (K P) P^T, V_hat = (V P) P^T; basis 256*r B/head amortised.

Stages: --stage l5 | loop | all
"""
import argparse
import json
import os
import struct
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMP = os.path.join(ROOT, "results/raw/kv16-16k/dump")
QD = os.path.join(ROOT, "results/raw/sel-fit/qdump-16k-q16d1.bin")
CKPT = os.path.join(ROOT, "results/raw/prefill-chain")
OUT = os.path.join(ROOT, "results/raw/kv-perloop")
NKV, NH, HD = 8, 24, 128
SCALE = np.float32(1.0 / np.sqrt(128.0))
NKEYS_LOOP = 16384
SAMPLE_T = 256

# ---------------------------------------------------------------- quantisers
def q_block_sym(X, bits, bs=32):
    """Per-block symmetric mid-rise, X (..., 128) f32 -> f32 recon."""
    L = 1 << bits
    shape = X.shape
    Y = X.reshape(-1, 4, bs)
    mx = np.abs(Y).max(2, keepdims=True)
    mx = np.maximum(mx, 1e-30)
    idx = np.floor((Y / mx + 1.0) * 0.5 * L)
    idx = np.clip(idx, 0, L - 1)
    rec = ((idx + 0.5) * (2.0 / L) - 1.0) * mx
    return rec.reshape(shape).astype(np.float32)


def q4_0(X, bs=32):
    """llama.cpp q4_0: per 32 block, d = max_abs/8, q = round(x/d)+8."""
    shape = X.shape
    Y = X.reshape(-1, 4, bs)
    d = np.abs(Y).max(2, keepdims=True) / 8.0
    d = np.maximum(d, 1e-30)
    q = np.clip(np.round(Y / d) + 8.0, 0, 15)
    rec = (q - 8.0) * d
    return rec.reshape(shape).astype(np.float32)


def qbytes(bits):
    return 128.0 * bits / 8.0 + 8.0  # 2 B f16 scale per 32-block (4 blocks)


def lowrank_V(V, C, r):
    lam, U = np.linalg.eigh(0.5 * (C + C.T))
    P = U[:, -r:]
    return (V @ P) @ P.T


def lowrank_K(K, S, r):
    """S-whitened PCA of K: top-r subspace for the visit's query covariance S."""
    lam, U = np.linalg.eigh(0.5 * (S + S.T))
    lam = np.maximum(lam, 1e-12)
    Sh = (U * np.sqrt(lam)) @ U.T
    Shi = (U / np.sqrt(lam)) @ U.T
    B = K.T.astype(np.float64) @ K.astype(np.float64)
    Bw = Sh @ B @ Sh
    lam2, U2 = np.linalg.eigh(0.5 * (Bw + Bw.T))
    P = Shi @ U2[:, -r:]
    return (K @ (P @ np.linalg.pinv(P))).astype(np.float32)


def pct(e):
    s = np.sort(np.asarray(e, np.float64).ravel())
    n = len(s)
    return dict(mean=100.0 * float(s.mean()),
                p90=100.0 * float(s[int(round((n - 1) * 0.90))]),
                p99=100.0 * float(s[int(round((n - 1) * 0.99))]),
                worst=100.0 * float(s[-1]))


def errstats(o, ref):
    diff = o - ref
    den = np.maximum((ref * ref).sum(-1), 1e-300)
    err = np.sqrt((diff * diff).sum(-1) / den)
    cos = (o * ref).sum(-1) / np.maximum(
        np.linalg.norm(o, axis=-1) * np.linalg.norm(ref, axis=-1), 1e-300)
    return err, cos


# ---------------------------------------------------------------- layer 5
def load_l5():
    def f32(name):
        return np.fromfile(os.path.join(DUMP, name), dtype="<f4")
    q = f32("l5_q.bin").reshape(96, NH, HD).astype(np.float32)
    bias = f32("l5_bias.bin").reshape(96, NH, 1025).astype(np.float32)
    idx = np.fromfile(os.path.join(DUMP, "l5_index.bin"), dtype="<i4").reshape(96, 16384)[:, :16160]
    mask = np.fromfile(os.path.join(DUMP, "l5_mask.bin"), dtype="<f2").reshape(96, 16384)[:, :16160]
    K = np.fromfile(os.path.join(DUMP, "l5_k.bin"), dtype="<f2").reshape(16384, NKV, HD)[:16160]
    V = np.fromfile(os.path.join(DUMP, "l5_v.bin"), dtype="<f2").reshape(16384, NKV, HD)[:16160]
    K = K.transpose(1, 0, 2).astype(np.float32)
    V = V.transpose(1, 0, 2).astype(np.float32)
    neg = np.where(np.isfinite(mask), 0.0, -np.inf).astype(np.float32)
    return q, bias, idx, neg, K, V


def l5_attn(q, bias, idx, neg, K, V):
    nt = q.shape[0]
    out = np.empty((nt, NH, HD), np.float32)
    for kv in range(NKV):
        for j3 in range(3):
            h = kv * 3 + j3
            s = SCALE * (q[:, h, :] @ K[kv].T)
            s += np.take_along_axis(bias[:, h, :], idx, axis=1) + neg
            s -= s.max(1, keepdims=True)
            w = np.exp(s)
            w /= w.sum(1, keepdims=True)
            out[:, h, :] = w @ V[kv]
    return out


def stage_l5():
    q, bias, idx, neg, K, V = load_l5()
    print(f"L5: {q.shape[0]} queries, {K.shape[1]} keys", flush=True)
    ref = l5_attn(q, bias, idx, neg, K, V)
    K4 = np.stack([q4_0(K[h]) for h in range(NKV)])
    V4 = np.stack([q4_0(V[h]) for h in range(NKV)])
    arms = {}
    t0 = time.time()

    def add(tag, Kx, Vx, bK, bV):
        o = l5_attn(q, bias, idx, neg, Kx, Vx)
        e, c = errstats(o, ref)
        arms[tag] = dict(even=pct(e[0::2]), odd=pct(e[1::2]), cos=float(c.mean()),
                         bK=bK, bV=bV, b=bK + bV)
        s = arms[tag]["odd"]
        print(f"  {tag:<22} {bK+bV:6.1f} B  odd {s['mean']:7.3f}  p99 {s['p99']:6.2f} "
              f"worst {s['worst']:6.2f}  cos {c.mean():.6f}  [{time.time()-t0:.0f}s]", flush=True)

    add("q4_0/q4_0", K4, V4, 72, 72)
    add("q4_0/V_exact", K4, V, 72, 0)
    add("K_exact/q4_0", K, V4, 0, 72)
    for b in (3, 2):
        add(f"q{b}/q{b}", np.stack([q_block_sym(K[h], b) for h in range(NKV)]),
            np.stack([q_block_sym(V[h], b) for h in range(NKV)]), qbytes(b), qbytes(b))
        add(f"q4_0/q{b}", K4, np.stack([q_block_sym(V[h], b) for h in range(NKV)]),
            72, qbytes(b))
        add(f"q{b}/q4_0", np.stack([q_block_sym(K[h], b) for h in range(NKV)]), V4,
            qbytes(b), 72)
    fit = np.arange(0, q.shape[0], 2)
    for r in (32, 16, 8):
        Vr = []
        for kv in range(NKV):
            O = np.concatenate([ref[fit, kv * 3 + j, :] for j in range(3)], 0)
            Vr.append(lowrank_V(V[kv], O.T @ O, r))
        add(f"q4_0/Vr{r}", K4, np.stack(Vr), 72, 2.0 * r)
    for r in (32, 16, 8):
        Kr = []
        for kv in range(NKV):
            S = np.zeros((HD, HD), np.float64)
            for j in range(3):
                qq = q[fit, kv * 3 + j, :].astype(np.float64)
                S += qq.T @ qq
            Kr.append(lowrank_K(K[kv], S, r))
        add(f"Kr{r}/q4_0", np.stack(Kr), V4, 2.0 * r, 72)
    for r in (16, 8):
        Kr, Vr = [], []
        for kv in range(NKV):
            S = np.zeros((HD, HD), np.float64)
            for j in range(3):
                qq = q[fit, kv * 3 + j, :].astype(np.float64)
                S += qq.T @ qq
            Kr.append(lowrank_K(K[kv], S, r))
            O = np.concatenate([ref[fit, kv * 3 + j, :] for j in range(3)], 0)
            Vr.append(lowrank_V(V[kv], O.T @ O, r))
        add(f"Kr{r}/Vr{r}", np.stack(Kr), np.stack(Vr), 2.0 * r, 2.0 * r)
    o4 = l5_attn(q, bias, idx, neg, K4, V4)
    e4, _ = errstats(o4, ref)
    for g in range(3):
        print(f"  q4_0 group {g}: {pct(e4[g::3])['mean']:.3f} mean", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(arms, open(os.path.join(OUT, "l5.json"), "w"), indent=1)
    print(f"wrote {os.path.join(OUT, 'l5.json')}", flush=True)


# ---------------------------------------------------------------- loop visits
def deq_row(row):
    out = np.empty(HD, np.float32)
    for b in range(4):
        d = np.frombuffer(row[b * 20:b * 20 + 2], dtype="<f2")[0].astype(np.float32)
        q = np.frombuffer(row[b * 20 + 2:b * 20 + 18], dtype=np.uint8)
        out[b * 32:b * 32 + 16] = d * ((q & 15).astype(np.float32) - 8)
        out[b * 32 + 16:b * 32 + 32] = d * ((q >> 4).astype(np.float32) - 8)
    return out


def load_q4(slot):
    b = open(os.path.join(CKPT, f"kv48-q16d3-s{slot:02}.bin"), "rb").read()
    payload = b[32:]
    hist = 12288 + 12288 + 27648 + 27648
    kv = (len(payload) - hist) // 2 if (len(payload) - hist) % (2 * NKV * 80) == 0 else len(payload) // 2
    maxk = kv // (NKV * 80)
    K = np.empty((NKV, maxk, HD), np.float32)
    V = np.empty((NKV, maxk, HD), np.float32)
    for h in range(NKV):
        for t in range(maxk):
            K[h, t] = deq_row(payload[(h * maxk + t) * 80:(h * maxk + t + 1) * 80])
            V[h, t] = deq_row(payload[kv + (h * maxk + t) * 80:kv + (h * maxk + t + 1) * 80])
    return K, V


def load_qdump():
    b = open(QD, "rb").read()
    ns, nh, hd, nqt = struct.unpack_from("<4I", b, 8)
    layers = list(struct.unpack_from(f"<{ns}I", b, 24))
    Q = np.frombuffer(b, dtype="<f4", count=nqt * ns * nh * hd,
                      offset=24 + 4 * ns).reshape(nqt, ns, nh, hd)
    return Q, layers


def loop_attn(Q, K, V):
    """Q (T,3,128) for one kv head, K/V (n,128) -> out (T,3,128), w (T,3,n)."""
    T = Q.shape[0]
    Qf = Q.reshape(-1, HD)
    s = SCALE * (Qf @ K.T)
    s -= s.max(1, keepdims=True)
    w = np.exp(s)
    w /= w.sum(1, keepdims=True)
    o = (w @ V).reshape(T, 3, HD)
    return o, w


def topk_idx(w, k=64):
    return np.argpartition(-w, k, axis=-1)[..., :k]


def stage_loop():
    Q, layers = load_qdump()
    rng = np.random.default_rng(20261204)
    nqt = Q.shape[0]
    tidx = np.sort(rng.choice(nqt, size=min(SAMPLE_T, nqt), replace=False))
    isfit = np.zeros(len(tidx), bool)
    isfit[0::2] = True
    fit = tidx[isfit]
    evpos = ~isfit
    print(f"qdump {nqt} tokens, sample {len(tidx)} (fit {len(fit)} / eval {evpos.sum()}), "
          f"layers {layers}", flush=True)
    res = {"visits": {}, "divergence": {}}
    t0 = time.time()
    for layer, slots in ((11, [1, 3, 5]), (17, [2, 4, 6])):
        K, V = load_q4(layer)
        K = K[:, :NKEYS_LOOP].copy()
        V = V[:, :NKEYS_LOOP].copy()
        print(f"L{layer}: K/V {K.shape}, K rms {np.sqrt((K*K).mean()):.3f} "
              f"V rms {np.sqrt((V*V).mean()):.3f}", flush=True)
        ref = {}
        top = {}
        ent = {}
        for vi, sl in enumerate(slots):
            O = np.empty((len(tidx), NH, HD), np.float32)
            TP = np.empty((len(tidx), NH, 64), np.int32)
            H = np.empty((len(tidx), NH), np.float32)
            for c in range(0, len(tidx), 128):
                sub = tidx[c:c + 128]
                o = np.empty((len(sub), NH, HD), np.float32)
                w = np.empty((len(sub), NH, NKEYS_LOOP), np.float32)
                for kv in range(NKV):
                    oo, ww = loop_attn(Q[sub, sl, kv * 3:kv * 3 + 3, :], K[kv], V[kv])
                    o[:, kv * 3:kv * 3 + 3, :] = oo
                    w[:, kv * 3:kv * 3 + 3, :] = ww.reshape(len(sub), 3, NKEYS_LOOP)
                O[c:c + len(sub)] = o
                TP[c:c + len(sub)] = topk_idx(w).reshape(len(sub), NH, 64)
                ww = np.clip(w, 1e-30, None)
                H[c:c + len(sub)] = (-(ww * np.log(ww)).sum(-1) / np.log(NKEYS_LOOP)).reshape(len(sub), NH)
                del o, w, ww
            ref[vi] = O
            top[vi] = TP
            ent[vi] = float(H.mean())
        div = {}
        for vi in (1, 2):
            a, b = ref[0][evpos], ref[vi][evpos]
            cos = (a * b).sum(-1) / np.maximum(
                np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-30)
            ov = np.empty(top[0].shape[:2], np.float32)
            for t in range(top[0].shape[0]):
                for h in range(top[0].shape[1]):
                    ov[t, h] = len(np.intersect1d(top[0][t, h], top[vi][t, h])) / 64.0
            div[f"v{vi}_vs_v0"] = dict(cos_mean=float(cos.mean()),
                                       cos_p10=float(np.quantile(cos, 0.10)),
                                       top64_overlap=float(ov.mean()))
        div["entropy"] = {f"v{vi}": ent[vi] for vi in range(3)}
        res["divergence"][f"L{layer}"] = div
        print(f"  divergence L{layer}: " + "  ".join(
            f"{k}: cos {v['cos_mean']:.4f} top64 {v['top64_overlap']:.3f}"
            for k, v in div.items() if k.startswith("v")), flush=True)
        print(f"  entropy L{layer}: " + " ".join(f"v{k} {v:.4f}" for k, v in div["entropy"].items()),
              flush=True)

        # fit covariances
        Cv = {}
        for vi in range(3):
            C = np.zeros((NKV, HD, HD), np.float64)
            for kv in range(NKV):
                O = ref[vi][isfit][:, kv * 3:kv * 3 + 3, :].reshape(-1, HD)
                C[kv] = O.T @ O
            Cv[vi] = C
        Csh = sum(Cv.values())
        Sq = {}
        for vi, sl in enumerate(slots):
            S = np.zeros((NKV, HD, HD), np.float64)
            for kv in range(NKV):
                qq = Q[fit, sl, kv * 3:kv * 3 + 3, :].reshape(-1, HD).astype(np.float64)
                S[kv] = qq.T @ qq
            Sq[vi] = S

        def score(idxs, Kx, Vx, sl):
            O = np.empty((len(idxs), NH, HD), np.float32)
            for c in range(0, len(idxs), 128):
                sub = idxs[c:c + 128]
                for kv in range(NKV):
                    o, _ = loop_attn(Q[sub, sl, kv * 3:kv * 3 + 3, :], Kx[kv], Vx[kv])
                    O[c:c + len(sub), kv * 3:kv * 3 + 3, :] = o
            return O

        ev = tidx[evpos]
        base = {vi: ref[vi][evpos] for vi in range(3)}
        arms = {}

        def eval_arm(tag, vi, Kx, Vx, bK, bV):
            o = score(ev, Kx, Vx, slots[vi])
            e, c = errstats(o, base[vi])
            arms.setdefault(tag, {})[f"v{vi}"] = dict(even=pct(e[0::2]), odd=pct(e[1::2]),
                                                      all=pct(e), cos=float(c.mean()),
                                                      bK=bK, bV=bV)
            s = arms[tag][f"v{vi}"]["all"]
            print(f"  L{layer} {tag:<20} v{vi} {bK+bV:6.1f} B  mean {s['mean']:7.3f} "
                  f"p99 {s['p99']:6.2f} worst {s['worst']:6.2f} cos {c.mean():.6f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)

        def qcell(name, bits, X):
            return np.stack([q4_0(X[h]) if name == "q4" else q_block_sym(X[h], bits)
                             for h in range(NKV)])

        combos = [
            ("Kq4/Vq3", 4, 3), ("Kq4/Vq2", 4, 2), ("Kq3/Vq4", 3, 4),
            ("Kq2/Vq4", 2, 4), ("Kq3/Vq3", 3, 3), ("Kq2/Vq2", 2, 2),
        ]
        for tag, bk, bv in combos:
            Kx = qcell(f"q{bk}", bk, K)
            Vx = qcell(f"q{bv}", bv, V)
            for vi in range(3):
                eval_arm(tag, vi, Kx, Vx, qbytes(bk), qbytes(bv))
            del Kx, Vx

        K4 = qcell("q4", 4, K)
        V4 = qcell("q4", 4, V)
        for r in (16, 8):
            Vx = [np.stack([lowrank_V(V[kv], Cv[vi][kv], r) for kv in range(NKV)])
                  for vi in range(3)]
            for vi in range(3):
                eval_arm(f"Kq4/Vr{r}_per", vi, K4, Vx[vi], 72, 2.0 * r)
                Vx[vi] = None
            del Vx
            Vx = [np.stack([lowrank_V(V[kv], Csh[kv], r) for kv in range(NKV)])
                  for vi in range(3)]
            for vi in range(3):
                eval_arm(f"Kq4/Vr{r}_sh", vi, K4, Vx[vi], 72, 2.0 * r)
                Vx[vi] = None
            del Vx
            for vi in range(3):
                Kx = np.stack([lowrank_K(K[kv], Sq[vi][kv], r) for kv in range(NKV)])
                eval_arm(f"Kr{r}/Vq4", vi, Kx, V4, 2.0 * r, 72)
                del Kx
        res["visits"][f"L{layer}"] = arms
        del K4, K, V, ref, top
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "loop.json"), "w"), indent=1)
    print(f"wrote {os.path.join(OUT, 'loop.json')}  total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    if a.stage in ("l5", "all"):
        stage_l5()
    if a.stage in ("loop", "all"):
        stage_loop()
