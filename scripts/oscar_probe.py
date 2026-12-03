#!/usr/bin/env python
"""OSCAR / WUSH attention-aware rotation probe for 2-bit KV (CPU, numpy only).

Instrument: results/raw/kv16-16k/dump  (layer 5, 96 query tokens, 16384 keys,
8 KV heads, 24 query heads, 128 dims; K/V are f16).

Layout and metric are copied from rust-engine/src/bin/attn-ports.rs:
  * Dump::load        -- file order, K row layout (token major, then head),
                         valid-keys-from-mask, nmax = max valid.
  * eval_rows/stats   -- out = sum_j w_j v_j / sum_j w_j over the valid keys;
                         per (token, head) rel_err = ||out-dense|| / ||dense||,
                         cos = <out,dense>/(|out||dense|), then mean/p90/p99/worst.
  * quantize          -- per-32-block symmetric RTN (lev = 2^(bits-1), step =
                         amax/lev, codes clipped to [-lev, lev-1], round half away
                         from zero like Rust's f32::round).
  * had_signs/rotate  -- the exact xorshift sign vector + D H D / sqrt(128).

Everything here is measured, not projected. Bytes are per key per head, the
convention of docs/methodology-sweep.md (q4 K = 72 B, joint q4 = 144 B).

Usage:  python scripts/oscar_probe.py [--dump DIR] [--out DIR]
"""
import argparse
import os
import sys
import time

import numpy as np

NQ, NH, NKV = 128, 24, 8
M64 = (1 << 64) - 1


# ----------------------------------------------------------------------------- io
def read_f16(path):
    return np.fromfile(path, dtype="<f2").astype(np.float64)


def deq_block_q4(src, out, off):
    """llama.cpp q4_0: byte j carries dim j in the low nibble, dim j+16 high."""
    d = np.frombuffer(src[off:off + 2].tobytes(), dtype="<f2")[0].astype(np.float64)
    b = np.frombuffer(src[off + 2:off + 18].tobytes(), dtype=np.uint8).astype(np.int64)
    out[:16] = d * ((b & 0xF) - 8)
    out[16:32] = d * ((b >> 4) - 8)


def load_dump(root):
    meta = {}
    with open(os.path.join(root, "meta.txt")) as fh:
        for tok in fh.read().split():
            k, _, v = tok.partition("=")
            meta[k] = v
    scale = float(meta.get("kq_scale", "0"))
    il = int(meta.get("il", "-1"))

    def pick(stem):
        a = os.path.join(root, stem + ".bin")
        return a if os.path.exists(a) else os.path.join(root, "l5_" + stem + ".bin")

    q = np.fromfile(pick("q"), dtype="<f4").astype(np.float64)
    bias = np.fromfile(pick("bias"), dtype="<f4").astype(np.float64)
    idx = np.fromfile(pick("index"), dtype="<i4")
    mask = read_f16(pick("mask")).astype(np.float32)
    kb, vb = pick("k"), pick("v")
    ksz, vsz = os.path.getsize(kb), os.path.getsize(vb)

    nt = q.size // (NQ * NH)
    nkv_t = idx.size // nt
    assert q.size == NQ * NH * nt, "q size"
    assert bias.size == 1025 * NH * nt, "bias size"
    assert mask.size == nkv_t * nt, "mask size"
    f16kv = ksz == nkv_t * NKV * 256
    assert f16kv or ksz == 72 * NKV * nkv_t, f"k neither q4_0 nor f16: {ksz}"
    assert vsz == ksz, "v size != k size"

    if f16kv:
        kraw = np.fromfile(kb, dtype="<f2").reshape(nkv_t, NKV, NQ).astype(np.float64)
        vraw = np.fromfile(vb, dtype="<f2").reshape(nkv_t, NKV, NQ).astype(np.float64)
    else:
        kraw = np.empty((nkv_t, NKV, NQ))
        vraw = np.empty((nkv_t, NKV, NQ))
        kby = np.fromfile(kb, dtype=np.uint8).reshape(nkv_t, NKV, 72)
        vby = np.fromfile(vb, dtype=np.uint8).reshape(nkv_t, NKV, 72)
        for j in range(nkv_t):
            for h in range(NKV):
                for b in range(4):
                    deq_block_q4(kby[j, h], kraw[j, h], 18 * b)
                    deq_block_q4(vby[j, h], vraw[j, h], 18 * b)

    fin = np.isfinite(mask.reshape(nt, nkv_t))
    valid = fin.sum(1).astype(np.int64)
    nmax = int(valid.max())
    # The Rust reader only reads j < valid[t]; that is exact only if the mask is a
    # contiguous prefix. Verify rather than assume.
    prefix_ok = all(
        bool(fin[t, :valid[t]].all()) and not bool(fin[t, valid[t]:].any())
        for t in range(nt)
    )
    assert prefix_ok, "mask is not a contiguous prefix; Rust reader would drop keys"

    return dict(
        K=kraw[:nmax].transpose(1, 0, 2).copy(),      # (8, nmax, 128)
        V=vraw[:nmax].transpose(1, 0, 2).copy(),
        Q=q.reshape(nt, NH, NQ),
        BIAS=bias.reshape(nt, NH, 1025),
        IDX=idx.reshape(nt, nkv_t)[:, :nmax],
        MASK=fin[:, :nmax],
        VALID=valid,
        nt=nt, nkv_t=nkv_t, nmax=nmax, scale=np.float64(scale), il=il,
        f16kv=f16kv, bytes_k=ksz,
    )


# -------------------------------------------------------------------------- metric
def metrics(out, dense):
    diff = out - dense
    err = np.sqrt((diff * diff).sum(-1) / np.maximum((dense * dense).sum(-1), 1e-300))
    dot = (out * dense).sum(-1)
    na = np.sqrt((out * out).sum(-1))
    nb = np.sqrt((dense * dense).sum(-1))
    return dict(err=err, cos=dot / np.maximum(na * nb, 1e-300))


def summarize(m):
    e = m["err"].ravel()
    s = np.sort(e)
    i90 = int(np.round((len(s) - 1) * 0.90))
    i99 = int(np.round((len(s) - 1) * 0.99))
    wi = int(np.argmax(e))
    return dict(mean=float(e.mean()), cos=float(m["cos"].mean()),
                p90=float(100 * s[i90]), p99=float(100 * s[i99]),
                worst=float(100 * s[-1]), worst_t=wi // NH, worst_h=wi % NH)


def weights(d, K=None):
    """softmax weights of the reference pass (same arithmetic as attn_pass)."""
    K = d["K"] if K is None else K
    W = np.empty((d["nt"], NH, d["nmax"]))
    neg = np.where(d["MASK"], 0.0, -np.inf)
    for kv in range(NKV):
        for j3 in range(3):
            h = kv * 3 + j3
            s = d["scale"] * (d["Q"][:, h, :] @ K[kv].T)
            s += np.take_along_axis(d["BIAS"][:, h, :], d["IDX"], axis=1)
            s += neg
            s -= s.max(1, keepdims=True)
            w = np.exp(s)
            W[:, h, :] = w / w.sum(1, keepdims=True)
    return W


def attn_pass(d, K, V, Q, Vout=None):
    """K, V: (8, nmax, 128) in the storage basis; Q: (nt, 24, 128) in the same
    basis. Vout[h] un-rotates the row output (orthogonal R, so o = o_rot @ R)."""
    out = np.empty((d["nt"], NH, NQ))
    neg = np.where(d["MASK"], 0.0, -np.inf)
    for kv in range(NKV):
        Kh, Vh = K[kv], V[kv]
        for j3 in range(3):
            h = kv * 3 + j3
            s = d["scale"] * (Q[:, h, :] @ Kh.T)
            s += np.take_along_axis(d["BIAS"][:, h, :], d["IDX"], axis=1)
            s += neg
            s -= s.max(1, keepdims=True)
            w = np.exp(s)
            w /= w.sum(1, keepdims=True)
            o = w @ Vh
            out[:, h, :] = (o @ Vout[kv]) if Vout is not None else o
    return out


def k_score_diag(d, Khat):
    """mean |delta score| over the valid keys, keys in the ORIGINAL basis."""
    tot, n = 0.0, 0
    for kv in range(NKV):
        for j3 in range(3):
            h = kv * 3 + j3
            qh = d["Q"][:, h, :]
            se = d["scale"] * (qh @ d["K"][kv].T)
            sq = d["scale"] * (qh @ Khat[kv].T)
            tot += float((np.abs(se - sq) * d["MASK"]).sum())
            n += int(d["MASK"].sum())
    return tot / n


def v_recon_rel(d, Vhat):
    num = den = 0.0
    for kv in range(NKV):
        num += float(((Vhat[kv] - d["V"][kv]) ** 2).sum())
        den += float((d["V"][kv] ** 2).sum())
    return float(np.sqrt(num / max(den, 1e-300)))


# ---------------------------------------------------------------------- quantisers
def rnd(x):
    """Rust f32::round -- half away from zero."""
    return np.trunc(x + np.copysign(0.5, x))


def q_blk32(X, bits, bs=32):
    """attn-ports quantize(): per-block symmetric RTN inside one token."""
    n, D = X.shape
    Y = X.reshape(n, D // bs, bs)
    lev = float(1 << (bits - 1))
    amax = np.abs(Y).max(2, keepdims=True)
    step = np.where(amax > 0, amax / lev, 1.0)
    c = np.clip(rnd(Y / step), -lev, lev - 1)
    return (c * step).reshape(n, D)


GA = [0.20, 0.28, 0.34, 0.40, 0.4528, 0.50, 0.58, 0.68]
GB = [0.90, 1.10, 1.30, 1.510, 1.70, 1.95, 2.30, 2.80]


def q_coord_fit(Xfit, grid_a=GA, grid_b=GB):
    """Per-coordinate 2-bit quantiser: levels {-b,-a,+a,+b} * rms_d, boundary at
    (a+b)/2 * rms_d, (a,b) chosen per coordinate by least squares on Xfit.
    The per-coordinate mean is subtracted first (free; see report)."""
    mu = Xfit.mean(0)
    Xc = Xfit - mu
    rms = np.sqrt((Xc * Xc).mean(0))
    rms = np.where(rms > 0, rms, 1.0)
    Z = np.abs(Xc) / rms
    best = np.full(rms.shape, np.inf)
    ba = np.zeros_like(rms)
    bb = np.ones_like(rms)
    for a in grid_a:
        for b in grid_b:
            if a >= b:
                continue
            lev = np.where(Z > 0.5 * (a + b), b, a) * rms
            e = ((np.abs(Xc) - lev) ** 2).sum(0)
            better = e < best
            best = np.where(better, e, best)
            ba = np.where(better, a, ba)
            bb = np.where(better, b, bb)
    return dict(mu=mu, a=ba, b=bb, rms=rms)


def q_coord(X, p):
    """4-level symmetric codebook {-b,-a,+a,+b}*rms about mu: the reconstruction is
    one of four levels, nothing else (a 2-bit code cannot be exact in a dead zone)."""
    lvl = np.where(np.abs(X - p["mu"]) / p["rms"] > 0.5 * (p["a"] + p["b"]),
                   p["b"], p["a"]) * p["rms"]
    return p["mu"] + np.sign(X - p["mu"]) * lvl


def q_coord_apply(X, fit_idx=None):
    p = q_coord_fit(X if fit_idx is None else X[fit_idx])
    return q_coord(X, p), p


def lloyds_4(Xfit, restarts=6, iters=15):
    """Per-coordinate optimal 4-level scalar codebook (1-D k-means, per-coordinate
    best of several quantile inits). The 2-bit scalar ceiling; decode needs a
    4-entry LUT per channel."""
    mu = Xfit.mean(0)
    sd = Xfit.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    qs = [np.array([0.125, 0.375, 0.625, 0.875]),
          np.array([0.05, 0.30, 0.70, 0.95]),
          np.array([0.02, 0.25, 0.75, 0.98])]
    inits = [(np.stack([-1.510, -0.4528, 0.4528, 1.510])[:, None] * sd[None, :] + mu[None, :])]
    for qq in qs:
        inits.append(np.quantile(Xfit, qq, axis=0))
    best = np.full(mu.shape, np.inf)
    Lbest = inits[0].T.copy()
    for L0 in inits:
        L = L0.T.copy()
        for _ in range(iters):
            k = ((Xfit[:, :, None] - L[None, :, :]) ** 2).argmin(2)
            for c in range(4):
                m = k == c
                cnt = m.sum(0)
                s = np.where(m, Xfit, 0.0).sum(0)
                L[:, c] = np.where(cnt > 0, s / np.maximum(cnt, 1), L[:, c])
        o = ((Xfit[:, :, None] - L[None, :, :]) ** 2).min(2).sum(0)
        better = o < best
        best = np.where(better, o, best)
        Lbest[better] = L[better]
    return Lbest.T


def q_lut(X, lev):
    L = lev.T
    k = ((X[:, :, None] - L[None, :, :]) ** 2).argmin(2)
    return np.take_along_axis(L[None].repeat(X.shape[0], 0), k[:, :, None], 2)[:, :, 0]


# ------------------------------------------------------------------------ rotations
def had_signs(seed):
    """port of attn-ports::had_signs (u64 xorshift)."""
    x = (seed * 0x9E3779B97F4A7C15 + 0x12345678) & M64
    s = np.empty(NQ)
    for i in range(NQ):
        x ^= (x << 13) & M64
        x ^= x >> 7
        x ^= (x << 17) & M64
        x &= M64
        s[i] = 1.0 if (x & 1) == 0 else -1.0
    return s


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


H128 = hadamard(NQ)


def wht_R(seed):
    """R = D H D / sqrt(128): symmetric, self-inverse (attn-ports::rotate)."""
    s = had_signs(seed)
    return (s[:, None] * H128 * s[None, :]) / np.sqrt(NQ)


def sqrtm_psd(S):
    w, U = np.linalg.eigh(0.5 * (S + S.T))
    return (U * np.sqrt(np.clip(w, 0.0, None))) @ U.T


def oscar_R(Qh, Kh, center_q=False, center_k=True):
    """S_q = E[q q^T] over the 96x3 query rows (or its centred version),
    S_k = E[k k^T] (centred by default), R = U^T where U diagonalises
    S_q^{1/2} S_k S_q^{1/2}. (R q).(R k) = q.k exactly."""
    Qc = Qh - Qh.mean(0) if center_q else Qh
    Kc = Kh - Kh.mean(0) if center_k else Kh
    Sq = Qc.T @ Qc / Qc.shape[0]
    Sk = Kc.T @ Kc / Kc.shape[0]
    A = sqrtm_psd(Sq) @ Sk @ sqrtm_psd(Sq)
    lam, U = np.linalg.eigh(0.5 * (A + A.T))
    return U.T, lam


def pca_R(X):
    Xc = X - X.mean(0)
    C = Xc.T @ Xc / Xc.shape[0]
    lam, U = np.linalg.eigh(C)
    return U.T, lam


def kurt(X):
    x = X.ravel() - X.mean()
    m2 = (x * x).mean()
    return float((x ** 4).mean() / max(m2 * m2, 1e-300))


def pred_energy(R, Sq, Sk):
    """sum_d a_d b_d with a = diag(R S_q R^T), b = diag(R S_k R^T): the coefficient
    of the score-error variance for an equal-relative-error per-coordinate
    quantiser. Rotation-invariant in its trace, NOT in this sum."""
    a = np.diag(R @ Sq @ R.T)
    b = np.diag(R @ Sk @ R.T)
    return float((a * b).sum())


# ------------------------------------------------------------------------- byte cost
def bytes_blk(bits, bs=32):
    return NQ * bits / 8.0 + (NQ // bs) * 2.0


def bytes_coord(bits, nmax, per_coord_b=8.0):
    """codes + per-channel table (mu, rms, a, b as 4 x f16 = 8 B; armortised over
    the keys of the cache)."""
    return NQ * bits / 8.0 + NQ * per_coord_b / nmax


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    ap.add_argument("--out", default="results/raw/oscar")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    d = load_dump(args.dump)
    print(f"dump il={d['il']} nt={d['nt']} n_kv_tensor={d['nkv_t']} "
          f"valid={d['VALID'].min()}..{d['VALID'].max()} nmax={d['nmax']} "
          f"scale={float(d['scale']):.10f} kv={'f16' if d['f16kv'] else 'q4_0'}")
    print(f"mask contiguous prefix: yes   idx range {d['IDX'].min()}..{d['IDX'].max()}")

    t0 = time.time()
    dense = attn_pass(d, d["K"], d["V"], d["Q"])
    print(f"reference dense (f16 K/V, unrotated): {time.time()-t0:.1f}s  "
          f"rms|out| {np.sqrt((dense**2).mean()):.4f}")

    rows = []

    def run(label, Ks, Vs, Qev, Vout, note, kb, vb):
        t = time.time()
        s = summarize(metrics(attn_pass(d, Ks, Vs, Qev, Vout), dense))
        s.update(label=label, note=note, k_bytes=kb, v_bytes=vb, tot=kb + vb)
        rows.append(s)
        print(f"  {label:<34} err {100*s['mean']:7.3f}%  cos {s['cos']:.6f}  "
              f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f} "
              f"(t{s['worst_t']},h{s['worst_h']})  {kb+vb:6.2f} B  [{time.time()-t:.1f}s]")
        return s

    fit_idx = np.arange(0, d["nmax"], 8)

    # ---------------- base reconstructions
    Kq4 = np.stack([q_blk32(d["K"][h], 4) for h in range(8)])
    Vq4 = np.stack([q_blk32(d["V"][h], 4) for h in range(8)])
    Kq2 = np.stack([q_blk32(d["K"][h], 2) for h in range(8)])
    Vq2 = np.stack([q_blk32(d["V"][h], 2) for h in range(8)])
    Kfit = np.stack([q_coord_apply(d["K"][h], fit_idx)[0] for h in range(8)])
    Vfit = np.stack([q_coord_apply(d["V"][h], fit_idx)[0] for h in range(8)])

    WR = [wht_R(h + 1) for h in range(8)]
    Khw = np.stack([q_blk32(d["K"][h] @ WR[h].T, 2) @ WR[h] for h in range(8)])
    Vhw = np.stack([q_blk32(d["V"][h] @ WR[h].T, 2) @ WR[h] for h in range(8)])
    Khwc = np.stack([q_coord_apply(d["K"][h] @ WR[h].T, fit_idx)[0] @ WR[h] for h in range(8)])
    Vhwc = np.stack([q_coord_apply(d["V"][h] @ WR[h].T, fit_idx)[0] @ WR[h] for h in range(8)])

    Qh_all = np.stack([d["Q"][:, 3*h:3*h+3, :].reshape(-1, NQ) for h in range(8)])
    Roc, lamK, SqK, SkK = [], [], [], []
    for h in range(8):
        R, lam = oscar_R(Qh_all[h], d["K"][h])
        Roc.append(R); lamK.append(lam)
        Qc = Qh_all[h]; SqK.append(Qc.T @ Qc / Qc.shape[0])
        Kc = d["K"][h] - d["K"][h].mean(0); SkK.append(Kc.T @ Kc / Kc.shape[0])
    Kosc = np.stack([q_coord_apply(d["K"][h] @ Roc[h].T, fit_idx)[0] @ Roc[h] for h in range(8)])
    Vosc = np.stack([q_coord_apply(d["V"][h] @ Roc[h].T, fit_idx)[0] @ Roc[h] for h in range(8)])
    KblkO = np.stack([q_blk32(d["K"][h] @ Roc[h].T, 2) @ Roc[h] for h in range(8)])
    VblkO = np.stack([q_blk32(d["V"][h] @ Roc[h].T, 2) @ Roc[h] for h in range(8)])

    VpcaR, lamV = [], []
    for h in range(8):
        R, lam = pca_R(d["V"][h])
        VpcaR.append(R); lamV.append(lam)
    Vpca = np.stack([q_coord_apply(d["V"][h] @ VpcaR[h].T, fit_idx)[0] @ VpcaR[h] for h in range(8)])

    levK = [lloyds_4(d["K"][h][fit_idx]) for h in range(8)]
    levV = [lloyds_4(d["V"][h][fit_idx]) for h in range(8)]
    Klut = np.stack([q_lut(d["K"][h], levK[h]) for h in range(8)])
    Vlut = np.stack([q_lut(d["V"][h], levV[h]) for h in range(8)])

    kb4, kb2 = bytes_blk(4), bytes_blk(2)
    kc2 = bytes_coord(2, d["nmax"])

    # ================= A. K only
    print("\n== A. K only (V exact) ==")
    run("q4 blk32 (engine)", Kq4, d["V"], d["Q"], None,
        "K half of attn-ports blk32/blk32 q4; expect 4.338%", kb4, 0.0)
    run("q2 blk32", Kq2, d["V"], d["Q"], None,
        "K half of attn-ports blk32 q2; expect 16.960%", kb2, 0.0)
    run("q2 coord-fit", Kfit, d["V"], d["Q"], None, "fitted per-channel clip, centred", kc2, 0.0)
    run("q2 blk32 + WHT", Khw, d["V"], d["Q"], None, "per-block RTN in the Rust WHT basis", kb2, 0.0)
    run("q2 coord + WHT", Khwc, d["V"], d["Q"], None, "fitted per-channel clip in the WHT basis", kc2, 0.0)
    run("q2 LUT ceiling", Klut, d["V"], d["Q"], None,
        "per-channel Lloyd-Max codebook, 2-bit scalar ceiling", bytes_coord(2, d["nmax"]), 0.0)
    print(f"       k_score_diag (mean |ds|): q4 {k_score_diag(d, Kq4):.5f}  "
          f"q2blk {k_score_diag(d, Kq2):.5f}  coord {k_score_diag(d, Kfit):.5f}  "
          f"wht {k_score_diag(d, Khwc):.5f}  oscar {k_score_diag(d, Kosc):.5f}  "
          f"lut {k_score_diag(d, Klut):.5f}")

    print("\n== A2. K only, rotated bases (stored codes un-rotated for the metric; equal")
    print("       in exact arithmetic to folding R into q at read time, verified below) ==")
    run("q2 coord + OSCAR", Kosc, d["V"], d["Q"], None,
        "fitted per-channel clip in the OSCAR basis", kc2, 0.0)
    run("q2 blk32 + OSCAR", KblkO, d["V"], d["Q"], None,
        "native per-block RTN in the OSCAR basis", kb2, 0.0)
    Qosc = np.empty_like(d["Q"])
    for h in range(NH):
        Qosc[:, h, :] = d["Q"][:, h, :] @ Roc[h // 3].T
    KoscR = np.stack([q_coord_apply(d["K"][h] @ Roc[h].T, fit_idx)[0] for h in range(8)])
    o_fold = attn_pass(d, KoscR, d["V"], Qosc)
    o_flat = attn_pass(d, Kosc, d["V"], d["Q"])
    print(f"       fold gate: stored R k + R q vs un-rotated path cos "
          f"{float((o_fold*o_flat).sum()/np.sqrt((o_fold**2).sum()*(o_flat**2).sum())):.12f} "
          f"max|d| {np.abs(o_fold-o_flat).max():.2e}")
    gate = np.stack([(d["K"][h] @ Roc[h].T) @ Roc[h] for h in range(8)])
    print(f"       rotation round-trip max|R^T R k - k| = {np.abs(gate-d['K']).max():.2e}")
    # ablations: which S_q / S_k makes the basis
    for tag, cq, ck in [("S_q centred", True, True), ("S_k uncentred", False, False)]:
        Kabl = []
        for h in range(8):
            R, _ = oscar_R(Qh_all[h], d["K"][h], center_q=cq, center_k=ck)
            Kabl.append(q_coord_apply(d["K"][h] @ R.T, fit_idx)[0] @ R)
        run(f"q2 coord + OSCAR ({tag})", np.stack(Kabl), d["V"], d["Q"], None, "", kc2, 0.0)

    # ================= mechanism
    print("\n== mechanism ==")
    qdc = []
    for h in range(8):
        qm = Qh_all[h].mean(0)
        qdc.append(np.linalg.norm(qm) / np.sqrt((Qh_all[h] ** 2).sum(1).mean()))
    print(f"  |mean_t q| / rms|q| per KV head: {np.mean(qdc):.4f} (1.0 = constant query)")
    for tag, X in [("none", d["K"]),
                   ("wht", np.stack([d["K"][h] @ WR[h].T for h in range(8)])),
                   ("oscar", np.stack([d["K"][h] @ Roc[h].T for h in range(8)]))]:
        print(f"  K {tag:<6} coord kurtosis {np.mean([kurt(X[h]) for h in range(8)]):6.2f}")
    for tag, X in [("none", d["V"]),
                   ("wht", np.stack([d["V"][h] @ WR[h].T for h in range(8)])),
                   ("vpca", np.stack([d["V"][h] @ VpcaR[h].T for h in range(8)]))]:
        print(f"  V {tag:<6} coord kurtosis {np.mean([kurt(X[h]) for h in range(8)]):6.2f}")
    lm = np.mean(np.stack(lamK), 0)
    print(f"  OSCAR lambda(K): min {lm[0]:.2e} max {lm[-1]:.2e} ratio {lm[-1]/max(lm[0],1e-300):.2e}"
          f"  tr A {lm.sum():.4f}")
    print(f"    share top1 {lm[-1]/lm.sum():.3f}  top8 {lm[-8:].sum()/lm.sum():.3f}  "
          f"top32 {lm[-32:].sum()/lm.sum():.3f}")
    lv = np.mean(np.stack(lamV), 0)
    print(f"  V-PCA lambda share: top1 {lv[-1]/lv.sum():.3f} top8 {lv[-8:].sum()/lv.sum():.3f} "
          f"top32 {lv[-32:].sum()/lv.sum():.3f}")
    print("  score-error predictor sum_d a_d b_d (a = q-energy, b = k-energy per coordinate),")
    print("  normalised to the unrotated basis -- should track k_score_diag:")
    p0 = np.mean([pred_energy(np.eye(NQ), SqK[h], SkK[h]) for h in range(8)])
    for tag, Rs in [("none", [np.eye(NQ)] * 8), ("wht", WR), ("oscar", Roc)]:
        p = np.mean([pred_energy(Rs[h], SqK[h], SkK[h]) for h in range(8)])
        print(f"    {tag:<6} sum_d a_d b_d / none = {p/p0:7.3f}   sqrt = {np.sqrt(p/p0):7.3f}")

    # ================= B. V only
    print("\n== B. V only (K exact) ==")
    run("q4 blk32", d["K"], Vq4, d["Q"], None,
        "V half of attn-ports blk32/blk32 q4; expect 6.153%", 0.0, kb4)
    run("q2 blk32", d["K"], Vq2, d["Q"], None,
        "V half of attn-ports blk32/blk32 q2; expect 29.132%", 0.0, kb2)
    run("q2 coord-fit", d["K"], Vfit, d["Q"], None, "fitted per-channel clip, centred", 0.0, kc2)
    run("q2 coord + WHT", d["K"], Vhwc, d["Q"], None, "WHT basis, fitted per-channel clip", 0.0, kc2)
    run("q2 coord + V-PCA", d["K"], Vpca, d["Q"], None, "V's own PCA basis", 0.0, kc2)
    run("q2 LUT ceiling", d["K"], Vlut, d["Q"], None, "2-bit scalar ceiling", 0.0, bytes_coord(2, d["nmax"]))
    print(f"       v_recon_rel: q4 {v_recon_rel(d, Vq4):.4f}  q2blk {v_recon_rel(d, Vq2):.4f}  "
          f"coord {v_recon_rel(d, Vfit):.4f}  wht {v_recon_rel(d, Vhwc):.4f}  "
          f"vpca {v_recon_rel(d, Vpca):.4f}  lut {v_recon_rel(d, Vlut):.4f}")

    # ================= C. joint
    print("\n== C. joint: (a) q4, then 2-bit with each rotation, same quantiser each row ==")
    run("(a) q4 blk32", Kq4, Vq4, d["Q"], None,
        "MUST reproduce 8.139% / cos 0.9966217", kb4, kb4)
    run("(b) q2 blk32, no rot", Kq2, Vq2, d["Q"], None,
        "MUST reproduce 35.065% / cos 0.9379", kb2, kb2)
    run("(c) q2 blk32 + WHT", Khw, Vhw, d["Q"], None,
        "WHT on K and V, engine's per-block q2", kb2, kb2)
    run("(d) q2 blk32 + OSCAR", KblkO, VblkO, d["Q"], None,
        "OSCAR on K and V (same R per KV head), per-block q2", kb2, kb2)
    run("(b') q2 coord, no rot", Kfit, Vfit, d["Q"], None,
        "fitted per-channel clip, no rotation", kc2, kc2)
    run("(c') q2 coord + WHT", Khwc, Vhwc, d["Q"], None, "", kc2, kc2)
    run("(d') q2 coord + OSCAR K, V-PCA", Kosc, Vpca, d["Q"], None,
        "OSCAR basis for K, V's own PCA basis", kc2, kc2)
    run("(d'') q2 coord + OSCAR both", Kosc, Vosc, d["Q"], None,
        "same OSCAR R on V", kc2, kc2)

    # ================= D. mixed precision
    print("\n== D. mixed precision: 2-bit base + a second 2-bit plane on top-m coords ==")
    print("   importance = q-energy x residual-energy per coordinate (OSCAR for K,")
    print("   V-PCA for V); both planes are ordinary 2-bit planes.")
    for m in (8, 16, 32, 48, 64):
        Kmx = np.stack([mixed2(d["K"][h], Roc[h], Qh_all[h], m) for h in range(8)])
        run(f"K mixed m={m} (V exact)", Kmx, d["V"], d["Q"], None,
            "K only, OSCAR basis", kc2 + m * 2.0 / 8.0, 0.0)
    for m in (8, 16, 32, 64):
        Vmx = np.stack([mixed2(d["V"][h], VpcaR[h], None, m) for h in range(8)])
        run(f"V mixed m={m} (K exact)", d["K"], Vmx, d["Q"], None,
            "V only, V-PCA basis", 0.0, kc2 + m * 2.0 / 8.0)
    for (mk, mv) in ((32, 64), (64, 96)):
        Kmx = np.stack([mixed2(d["K"][h], Roc[h], Qh_all[h], mk) for h in range(8)])
        Vmx = np.stack([mixed2(d["V"][h], VpcaR[h], None, mv) for h in range(8)])
        run(f"joint K m={mk} V m={mv}", Kmx, Vmx, d["Q"], None,
            "mixed precision both sides",
            kc2 + mk * 2.0 / 8.0, kc2 + mv * 2.0 / 8.0)

    # ================= E. why V does not respond to per-coordinate rate
    print("\n== E. weight profile: is the output error a smooth average or a few keys? ==")
    W = weights(d)
    w2 = (W ** 2).sum(-1)
    neff = 1.0 / w2
    print(f"  attention participation 1/sum w^2: mean {neff.mean():.2f}  p10 {np.percentile(neff,10):.2f}"
          f"  p50 {np.percentile(neff,50):.2f}  p90 {np.percentile(neff,90):.2f}")
    print("  K side: logit error rms over keys vs the error at the key the softmax uses:")
    for tag, Khat in [("q4 blk32", Kq4), ("q2 coord", Kfit), ("q2 coord+WHT", Khwc),
                      ("q2 LUT ceiling", Klut), ("q2 coord+OSCAR", Kosc)]:
        spread = 0.0
        top = 0.0
        for kv in range(NKV):
            dK = Khat[kv] - d["K"][kv]
            for j3 in range(3):
                h = kv * 3 + j3
                ds = d["scale"] * (d["Q"][:, h, :] @ dK.T)
                w = W[:, h, :]
                imax = w.argmax(1)
                spread += float(np.sqrt((ds * ds).mean(1)).mean())
                top += float(np.abs(ds[np.arange(d["nt"]), imax] - (w * ds).sum(1)).mean())
        print(f"    {tag:<16} logit rms {spread/24:.4f}   |top-1 logit error - weighted mean| {top/24:.4f}")
    for tag, Vhat in [("q2 coord+WHT", Vhwc), ("q2 LUT", Vlut), ("q4 blk32", Vq4)]:
        num_t = 0.0; num_1 = 0.0; num_8 = 0.0; white = 0.0; n = 0
        for kv in range(NKV):
            dV = Vhat[kv] - d["V"][kv]
            mse_key = (dV * dV).mean(1).mean()
            for j3 in range(3):
                h = kv * 3 + j3
                w = W[:, h, :]
                tot = w @ dV
                num_t += float((tot * tot).sum())
                white += float((w * w).sum(1).sum()) * mse_key
                for t in range(d["nt"]):
                    idx = np.argsort(-w[t])[:8]
                    num_1 += float((w[t, idx[0]] * dV[idx[0]]) @ (w[t, idx[0]] * dV[idx[0]]))
                    s8 = (w[t, idx][:, None] * dV[idx]).sum(0)
                    num_8 += float(s8 @ s8)
                n += d["nt"]
        print(f"  {tag:<14} top-1 key share of output error energy {num_1/num_t:6.3f}  "
              f"top-8 {num_8/num_t:6.3f}  measured/white-noise prediction {num_t/max(white,1e-30):7.2f}")

    # ================= csv
    csv = os.path.join(args.out, "oscar.csv")
    with open(csv, "w") as fh:
        fh.write("label,mean,cos,p90,p99,worst,worst_t,worst_h,k_bytes,v_bytes,tot,note\n")
        for r in rows:
            fh.write("{},{:.5f},{:.7f},{:.5f},{:.5f},{:.5f},{},{},{:.3f},{:.3f},{:.3f},{}\n".format(
                r["label"], r["mean"], r["cos"], r["p90"], r["p99"], r["worst"],
                r["worst_t"], r["worst_h"], r["k_bytes"], r["v_bytes"], r["tot"],
                r["note"].replace(",", ";")))
    print(f"\nwrote {csv}   total {time.time()-t_start:.1f}s")
    return 0


def mixed2(X, R, Qimp, m):
    """2-bit base in basis R plus a second 2-bit plane on the m coordinates with
    the largest importance (Qimp: q-energy, or None = residual energy)."""
    Y = X @ R.T
    base, p = q_coord_apply(Y)
    res = Y - base
    imp = (res * res).mean(0)
    if Qimp is not None:
        Qr = Qimp @ R.T
        imp = imp * (Qr * Qr).mean(0)
    top = np.argsort(-imp)[:m]
    add = np.zeros_like(res)
    for dd in top:
        col = res[:, dd]
        mu = col.mean()
        rms = float(np.sqrt(((col - mu) ** 2).mean()))
        if rms <= 0:
            continue
        lev = np.array([-1.51, -0.4528, 0.4528, 1.51]) * rms + mu
        add[:, dd] = lev[np.abs(col[:, None] - lev[None, :]).argmin(1)]
    return (base + add) @ R


if __name__ == "__main__":
    sys.exit(main())
