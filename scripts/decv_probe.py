#!/usr/bin/env python
"""Exact attention-output V decoder on the 16K dump (CPU, numpy only).

The V container is the V40/V25 one: per-channel Lloyd levels in the WHT basis,
per-head 2/3-bit `33233222` (40.000 B codes + table), reconstructed by a
per-head 128x128 decoder `Vhat = b + U A` folded into the reduce phase.

What changes here is *how A is fitted*.  Three families:

  perkey   min_A ||V - (b + U A)||^2                     (the K9 converter: per-key MSE)
  denseW   min_A sum_r ||W_r(b+UA) - O_r||^2/nrm_r^2      (V40: dense-K weights, dense target)
  q?W      min_A sum_r ||W?r(b+UA) - O_r||^2/nrm_r^2      (read-time K weights, dense target)

W?r is the softmax of the *quantised* K the engine will actually read, so the
decoder is fitted on the real attention outputs under the real read path.  The
fit is the ridge-anchored normal equation (`fit_dec_anchor`, CG/ridge), 129x129
per KV head, anchored to the per-key fit.  `self` target = W V_f16, i.e. the
V-only optimum under the read weights (no K-error cancellation).

Key map: results/raw/prefill-chain/kv48-q16d3-s05.bin is key-shifted by 14
positions against the dump (file row t = dump row t+14, nearest-neighbour
agreement 100%).  `aligned` builds dump key j <- file row j-14; every joint
number below uses that map.

Usage:  python scripts/kwriter_probe.py --stage dec --arm v
        python scripts/decv_probe.py [--heads N] [--resume]
"""
import argparse
import gc
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kwriter_probe import Probe, NKV, NQ, pct, q_blk32, fit_lev, code_of, u_of  # noqa: E402
from oscar_probe import wht_R  # noqa: E402
from vwriter_probe import (fit_dec_key, fit_dec_anchor, vhat_of, encode_cd,  # noqa: E402
                           key_weights, rows_of)

VBITS = [3, 3, 2, 3, 3, 2, 2, 2]
CKPT = r"results\raw\prefill-chain\kv48-q16d3-s05.bin"
K9 = r"..\inkling-500k-wt\k9\results\raw\k9-ckpt-u32-all\k9-q16d3-k9-s05.k9"
HD = 128

# (name, V source, fit-K, mu, target)  fit-K: dense | q72 | q80 | None(perkey)
ARMS = [
    ("denseW.1cd.03/f16", "f16", "dense", 0.03, "dense", 2),
    ("cd_q72W.1/f16", "f16", "q72", 0.1, "dense", 3),
]
EVALS = ("vonly", "k72", "k80")
WMAP = {"vonly": "dense", "k72": "q72", "k80": "q80"}


# ------------------------------------------------------------------ engine rows
def q4_dec(row):
    out = np.empty(HD, np.float32)
    for blk in range(4):
        d = np.frombuffer(row[blk * 20:blk * 20 + 2], dtype="<f2")[0].astype(np.float32)
        q = np.frombuffer(row[blk * 20 + 2:blk * 20 + 18], dtype=np.uint8)
        out[blk * 32:blk * 32 + 16] = d * ((q & 15).astype(np.float32) - 8)
        out[blk * 32 + 16:blk * 32 + 32] = d * ((q >> 4).astype(np.float32) - 8)
    return out


def load_ckpt(path):
    raw = open(path, "rb").read()
    assert raw[:6] == b"INKP48", raw[:8]
    wht = struct.unpack_from("<I", raw, 24)[0]
    assert wht == 0, f"WHT-rotated checkpoint ({wht}); this probe wants the legacy basis"
    payload = raw[32:]
    hist = 12288 + 12288 + 27648 + 27648
    if len(payload) > hist and (len(payload) - hist) % (2 * NKV * 80) == 0:
        payload = payload[:len(payload) - hist]
    assert len(payload) % (2 * NKV * 80) == 0, len(payload)
    kv = len(payload) // 2
    return payload[:kv], payload[kv:], kv // (NKV * 80)


def find_shift(pr, Kb, maxk, rows=64):
    """file row t <-> dump row t+shift (mode of the nearest-neighbour offset)."""
    R = np.stack([q4_dec(Kb[t * 80:(t + 1) * 80]) for t in range(20, 20 + rows)])
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    D = pr.K[0][:20 + rows + 64]
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    best = (R @ D.T).argmax(1)
    dif = best - np.arange(20, 20 + rows)
    vals, cnt = np.unique(dif, return_counts=True)
    return int(vals[cnt.argmax()]), float(cnt.max() / rows)


def head_pair(pr, Kb, Vb, maxk, h, shift):
    """aligned (K, V) for one KV head: dump j <- file j-shift; j<=shift <- q4(dump)."""
    n = pr.nmax
    Ka = np.empty((n, HD), np.float32)
    Va = np.empty((n, HD), np.float32)
    for j in range(n):
        if j == 0 or j <= shift:
            Ka[j] = q_blk32(pr.K[h][j:j + 1].astype(np.float64), 4)[0]
            Va[j] = q_blk32(pr.V[h][j:j + 1].astype(np.float64), 4)[0]
        else:
            t = j - shift
            Ka[j] = q4_dec(Kb[(h * maxk + t) * 80:(h * maxk + t + 1) * 80])
            Va[j] = q4_dec(Vb[(h * maxk + t) * 80:(h * maxk + t + 1) * 80])
    return Ka, Va


def weights_with(pr, Kl, kv):
    """softmax attention weights (probe bias/mask) for a given K of one KV head."""
    W = np.empty((pr.nt, 3, pr.nmax), np.float32)
    for j3 in range(3):
        hh = kv * 3 + j3
        s = pr.scale * (pr.Q[:, hh, :] @ Kl.T)
        s += np.take_along_axis(pr.BIAS[:, hh, :], pr.IDX, axis=1) + pr.neg
        s -= s.max(1, keepdims=True)
        w = np.exp(s)
        w /= w.sum(1, keepdims=True)
        W[:, j3, :] = w
    return W


# ------------------------------------------------------------------ V container
def v_codes(V, h, R):
    Y = V @ R.T
    L = fit_lev(Y.astype(np.float32), 1 << VBITS[h], iters=10)
    Ln = L / np.maximum(np.abs(L).max(1, keepdims=True), 1e-30)
    c = code_of(Y.astype(np.float32), L)
    return u_of(c, Ln), c, Ln


def head_err(W, Vhat, Ot, nf):
    o = W @ Vhat.astype(np.float64)
    e = np.linalg.norm(o - Ot, axis=1) / nf
    return e.reshape(-1, 3)


def encode_arm(Vsrc, h, U, tk, c, Ln, Wf, Of, nff, s_key, mu, rounds=2, sweeps=3):
    """V40 encode loop: w1-anchored decoder fit + per-key CD re-encode."""
    for _ in range(rounds):
        U = u_of(c, Ln)
        tk = fit_dec_key(U, Vsrc, s_key)
        th = fit_dec_anchor(U, Vsrc, Wf, Of, nff, mu, tk)
        c = encode_cd(Vsrc, th, c, Ln, sweeps)
    U = u_of(c, Ln)
    tk = fit_dec_key(U, Vsrc, s_key)
    th = fit_dec_anchor(U, Vsrc, Wf, Of, nff, mu, tk)
    return U, th, c


# ------------------------------------------------------------------- K9 baseline
def load_k9(path, nmax):
    b = open(path, "rb").read()
    assert b[:4] in (b"K9C1", b"K9C2"), b[:4]
    n = struct.unpack_from("<I", b, 8)[0]
    off = 20
    geom = np.frombuffer(b, dtype=np.uint32, count=NKV * HD, offset=off).copy()
    off += NKV * HD * 4
    P = (np.frombuffer(b, dtype=np.float16, count=NKV * HD * HD, offset=off)
         .astype(np.float32).reshape(NKV, HD, HD))
    off += NKV * HD * HD * 2
    levels = []
    for h in range(NKV):
        ln = struct.unpack_from("<I", b, off)[0]
        off += 4
        levels.append(np.frombuffer(b, dtype=np.float16, count=ln, offset=off)
                      .astype(np.float32))
        off += ln * 2
    codes = np.frombuffer(b, dtype=np.uint8, count=n * 384, offset=off).copy()
    off += n * 384
    signs = np.frombuffer(b, dtype=np.uint8, count=n * 64, offset=off).copy()
    off += n * 64
    norms = np.frombuffer(b, dtype=np.uint8, count=n * 8, offset=off).copy()
    off += n * 8
    nscale = np.frombuffer(b, dtype=np.float32, count=NKV, offset=off).copy()
    off += NKV * 4
    U, S, SQ = [], [], []
    if b[:4] != b"K9C2":
        raise SystemExit("decv wants K9C2")
    for h in range(NKV):
        nt = struct.unpack_from("<I", b, off)[0]
        off += 4
        U.append(np.frombuffer(b, dtype=np.float16, count=HD * nt, offset=off)
                 .astype(np.float32).reshape(HD, nt))
        off += HD * nt * 2
        S.append(np.frombuffer(b, dtype=np.float16, count=1024, offset=off)
                 .astype(np.float32).reshape(32, 32))
        off += 1024 * 2
        SQ.append(np.frombuffer(b, dtype=np.float16, count=128, offset=off)
                  .astype(np.float32).reshape(32, 4))
        off += 128 * 2
    vlev, vdec, vbias = [], [], []
    for h in range(NKV):
        vlev.append(np.frombuffer(b, dtype=np.float16, count=HD * 8, offset=off)
                    .astype(np.float32).reshape(HD, 8))
        off += HD * 8 * 2
        vdec.append(np.frombuffer(b, dtype=np.float16, count=HD * HD, offset=off)
                    .astype(np.float32).reshape(HD, HD))
        off += HD * HD * 2
        vbias.append(np.frombuffer(b, dtype=np.float32, count=HD, offset=off).copy())
        off += HD * 4
    vcodes = np.frombuffer(b, dtype=np.uint8, count=n * 320, offset=off).copy()
    m = min(n, nmax)
    bitK = np.unpackbits(codes.reshape(n, 384), axis=1, bitorder="little")[:m]
    bitV = np.unpackbits(vcodes.reshape(n, 320), axis=1, bitorder="little")[:m]
    VOFF = [0]
    for bb in VBITS[:-1]:
        VOFF.append(VOFF[-1] + bb * 16)
    Ka, Va = [], []
    for h in range(NKV):
        g = geom[h * HD:(h + 1) * HD]
        bo = (g & 0xFFF).astype(np.int64)
        bb = ((g >> 12) & 7).astype(np.int64)
        lv = (g >> 17).astype(np.int64)
        kh = np.empty((m, HD), np.float32)
        for c in range(HD):
            if bb[c] == 0:
                kh[:, c] = levels[h][lv[c]]
            else:
                v = np.zeros(m, np.int32)
                for j in range(int(bb[c])):
                    v |= bitK[:, bo[c] + j].astype(np.int32) << j
                kh[:, c] = levels[h][lv[c] + v]
        sb = signs.reshape(n, 8, 8)[:m, h]
        y2 = np.empty((m, 32), np.float32)
        for k in range(32):
            y2[:, k] = SQ[h][k][(sb[:, k // 4] >> (2 * (k % 4))) & 3]
        nd = norms.reshape(n, 8)[:m, h].astype(np.float32) / 255.0 * nscale[h]
        kh += ((y2 @ S[h]) * nd[:, None]) @ U[h].T
        Ka.append(kh @ P[h])
        u = np.empty((m, HD), np.float32)
        for d in range(HD):
            base = VOFF[h] * 8 + d * VBITS[h]
            v = np.zeros(m, np.int32)
            for j in range(VBITS[h]):
                v |= bitV[:, base + j].astype(np.int32) << j
            u[:, d] = vlev[h][d][v]
        Va.append(u @ vdec[h] + vbias[h])           # writer layout vdec[code, out]
    return Ka, Va


# ------------------------------------------------------------------------ driver
def run(pr, args):
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    even = (np.arange(pr.nt) % 2) == 0
    odd = ~even
    fit_rows = np.repeat(even, 3)
    part = os.path.join(args.out, "decv_partial.npz")

    arms = [a for a in ARMS if not args.quick or a[1] == "f16"]
    nh = min(args.heads, NKV)
    keys = list(EVALS) + ["q4v"]
    def ak(n, k):
        return (n + "__" + k).replace("/", "_")

    acc = {ak(a[0], k): np.zeros((nh, pr.nt, 3)) for a in arms for k in EVALS}
    acc.update({ak("base q4 V", k): np.zeros((nh, pr.nt, 3)) for k in EVALS})
    hstart = 0
    if args.resume and os.path.exists(part):
        z = np.load(part)
        hstart = int(z["h"])
        for k in acc:
            if k in z:
                acc[k] = z[k]
        print(f"  resume at head {hstart}", flush=True)

    Kb, Vb, maxk = load_ckpt(args.ckpt)
    shift, frac = find_shift(pr, Kb, maxk)
    print(f"\n== exact attention-output V decoder (decv) ==", flush=True)
    print(f"  ckpt maxk {maxk}, dump key shift {shift} (NN agreement {frac:.0%})  "
          f"{len(arms)} arms, heads {hstart}..{nh-1}", flush=True)

    for h in range(hstart, nh):
        Ka, Va = head_pair(pr, Kb, Vb, maxk, h, shift)
        Kq72 = q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32)
        W = {"dense": weights_with(pr, pr.K[h], h).reshape(-1, pr.nmax),
             "q72": weights_with(pr, Kq72, h).reshape(-1, pr.nmax),
             "q80": weights_with(pr, Ka, h).reshape(-1, pr.nmax)}
        O = pr.dense[:, 3 * h:3 * h + 3, :].reshape(-1, HD).astype(np.float64)
        nf = np.linalg.norm(O, axis=1)
        Of, nff, Wf = O[fit_rows], nf[fit_rows], {k: W[k][fit_rows] for k in W}
        Os = W["q80"] @ pr.V[h].astype(np.float64)
        s_key = key_weights(dict(Wq=W["dense"], nrm=nf, V=pr.V[h]), fit_rows, "w1")
        for k in EVALS:
            acc[ak("base q4 V", k)][h] = head_err(W[WMAP[k]], Va, O, nf)
        srcs = {}
        for vs, Vsrc in (("f16", pr.V[h]), ("q4", Va)):
            U, c, Ln = v_codes(Vsrc, h, wht_R(h + 1))
            srcs[vs] = (U, fit_dec_key(U, Vsrc, None), Vsrc, c, Ln)
        for name, vs, wk, mu, tgt, cd in arms:
            U, tk, Vsrc = srcs[vs][:3]
            if cd == 3:
                U, th, _ = encode_arm(Vsrc, h, U, tk, srcs[vs][3], srcs[vs][4],
                                      Wf["dense"], Of, nff, s_key, mu, 2)
                tk = fit_dec_key(U, Vsrc, s_key)
                th = fit_dec_anchor(U, Vsrc, Wf[wk], Of, nff, mu, tk)
            elif cd:
                U, th, _ = encode_arm(Vsrc, h, U, tk, srcs[vs][3], srcs[vs][4],
                                      Wf[wk], Of, nff, s_key, mu, cd)
            elif mu == 0.0:
                th = tk
            else:
                th = fit_dec_anchor(U, Vsrc, Wf[wk], Of, nff, mu, tk)
            Vh = (th[0] + U @ th[1:]).astype(np.float32)
            for k in EVALS:
                acc[ak(name, k)][h] = head_err(W[WMAP[k]], Vh, O, nf)
            del th, Vh
        del Ka, Va, Kq72, W, O, nf, Of, nff, Wf, Os, srcs
        gc.collect()
        np.savez(part, h=h + 1, **acc)
        print(f"    kv{h} done [{time.time()-t0:.0f}s]", flush=True)

    done = min(nh, int(np.load(part)["h"])) if (args.resume and os.path.exists(part)) else nh

    def stat(name, key):
        e = acc[ak(name, key)][:done]
        return pct(e[:, odd, :].ravel()), pct(e.ravel())

    rows = []

    def rec(tag, name, key, vb, kb, note=""):
        s, a = stat(name, key)
        cos = 0.0
        print(f"  {tag:<44} odd {s['mean']:7.3f}%  p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  "
              f"worst {s['worst']:6.2f}  | all {a['mean']:6.3f}  {vb+kb:6.2f} B", flush=True)
        rows.append(dict(tag=tag, kb=kb, vb=vb, odd=s, all=a, cos=cos, note=note))

    print("\n  -- results (odd test, 48 tokens x 24 heads = 1152 rows) --", flush=True)
    rec("BASE q4 V only (K exact)", "base q4 V", "vonly", 72.0, 0.0, "engine q4 V, aligned")
    rec("BASE q4 V + K q4 72B", "base q4 V", "k72", 72.0, 72.0, "reproduces 8.08")
    rec("BASE q4 V + K q4 80B engine", "base q4 V", "k80", 72.0, 80.0, "q4 cell, aligned")
    for name, vs, wk, mu, tgt, cd in arms:
        rec(f"{name} V-only", name, "vonly", 40.063, 0.0)
        rec(f"{name} + K q4 72B", name, "k72", 40.063, 72.0)
        rec(f"{name} + K q4 80B engine", name, "k80", 40.063, 57.194)

    with open(os.path.join(args.out, "decv.csv"), "w") as fh:
        fh.write("tag,v_bytes,k_bytes,odd_mean,odd_p90,odd_p99,odd_worst,all_mean,note\n")
        for r in rows:
            fh.write("{},{:.3f},{:.3f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{}\n".format(
                r["tag"], r["vb"], r["kb"], r["odd"]["mean"], r["odd"]["p90"],
                r["odd"]["p99"], r["odd"]["worst"], r["all"]["mean"],
                r["note"].replace(",", ";")))
    print(f"\n  wrote {args.out}/decv.csv  [{time.time()-t0:.0f}s]", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=r"results\raw\kv16-16k\dump")
    ap.add_argument("--out", default=r"results\raw\decv")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--heads", type=int, default=8)
    a = ap.parse_args()
    pr = Probe(a.dump)
    return run(pr, a)


if __name__ == "__main__":
    sys.exit(main())











