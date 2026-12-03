#!/usr/bin/env python
"""Per-KV-head V-writer map for a 2-bit V cache, with an attention-weighted loss.

Instrument: results/raw/kv16-16k/dump (layer 5, 96 query tokens, 16160 keys,
8 KV heads x 3 query heads x 128 dims, f16 K/V).  Metric is oscar_probe's:
per (token, query head) rel_err = ||out-dense||/||dense||, mean/p90/p99/worst,
plus the new per-query top-5% key reconstruction error (this arm's target).

Model, per KV head.  A 2^b-bit cache stores one code c_j per key and decodes

    Vhat_j = b + A u(c_j),        u_d = lev_d[c_jd]                   (1)

with lev_d a per-channel 2^b-level codebook and b (128), A (128x128).  A is
folded into W_o at read time, so the read is exactly

    o_r = sum_j w_rj Vhat_j = b + A sum_j w_rj u(c_j)                  (2)

The brief's writer M is the encoder; M^-1 is the special case A = M^-1.

Decoder loss (the brief's E, made concrete):

    min_A  sum_r ||o_r - sum_j w_rj Vhat_j||^2 / ||o_r||^2
         + lam * sum_j s_j ||V_j - Vhat_j||^2                         (3)

The first term is the measured output error (288 equations: overfits alone).
The second is the attention-weighted per-key reconstruction, with s_j the key
importance profile from the query set (see WEIGHTS below).  The two are
combined by anchoring A to the weighted per-key decoder A_key:

    A = argmin ||...||_out^2 + mu ||A - A_key||^2                    (4)

which is always well posed (mu > 0) and interpolates between "pure output fit"
(mu -> 0) and "weighted per-key fit" (mu -> inf).  mu and the profile are
chosen by 4-fold cross-validation inside the even tokens; odd tokens are the
clean test.

WEIGHTS (per key j, from the fit tokens):
  uniform : s_j = 1
  w1      : s_j = sum_r w_rj / ||o_r||           (first moment; the brief's E)
  w2      : s_j = sum_r (w_rj / ||o_r||)^2        (second moment; independent
                                                   errors give output ~ s_j)
  top5    : s_j = sum_r w_rj 1[j in top 5% of row r by w]   (top-5% emphasis)
  top2    : same, top 2%

Encoder: per-channel nearest level, or coordinate descent on ||V_j-b-Au||^2
(a lattice decoder; write-time only).  Also reported: a query-weighted
channel boost (2-bit base + a residual plane on the top-m channels).

Bytes: 128*bits/8 B V/head + per-channel table amortised (8 B/chan) + A, b
once per layer (32 KiB/head at f16).

Usage:
  python scripts/vwriter_probe.py --dump results/raw/kv16-16k/dump \
      --out results/raw/vwriter [--bits 2,3] [--boost 1,2] [--quick]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oscar_probe import (  # noqa: E402
    load_dump, attn_pass, weights, q_blk32, wht_R, pca_R, NQ, NH, NKV,
)

VNORM = np.sqrt(NQ)          # |V_j| is exactly sqrt(128) in this dump


# --------------------------------------------------------------------- metric
def pct(e):
    s = np.sort(np.asarray(e).ravel())
    n = len(s)
    return dict(mean=100.0 * float(s.mean()),
                p90=100.0 * float(s[int(np.round((n - 1) * 0.90))]),
                p99=100.0 * float(s[int(np.round((n - 1) * 0.99))]),
                worst=100.0 * float(s[-1]))


# ----------------------------------------------------------------------- data
def pack(d, W, kv):
    V = d["V"][kv]
    Wq = W[:, kv * 3:kv * 3 + 3, :].reshape(-1, d["nmax"])
    O = Wq @ V
    nrm = np.linalg.norm(O, axis=1)
    return dict(V=V, Wq=Wq, O=O, nrm=nrm)


def rows_of(tok_mask):
    return np.repeat(tok_mask, 3)


def err_vhat(Vhat, P):
    Ohat = P["Wq"] @ Vhat
    return np.linalg.norm(Ohat - P["O"], axis=1) / P["nrm"]


def err_top(Vhat, P, frac=0.05):
    """per (token,head): weighted rms reconstruction error over the top-frac
    keys of that row, relative to |V|.  The arm's stated target."""
    V = P["V"]
    e2 = ((V - Vhat) ** 2).sum(1)
    k = max(1, int(round(frac * V.shape[0])))
    Wq = P["Wq"]
    idx = np.argpartition(-Wq, k, axis=1)[:, :k]
    wr = np.take_along_axis(Wq, idx, 1)
    er = np.take_along_axis(np.broadcast_to(e2, Wq.shape), idx, 1)
    return np.sqrt((wr * er).sum(1) / np.maximum(wr.sum(1), 1e-300)) / VNORM


# ---------------------------------------------------------------- key weights
def key_weights(P, rmask, kind):
    Wq = P["Wq"][rmask]
    nrm = P["nrm"][rmask]
    x = Wq / nrm[:, None]
    if kind == "uniform":
        s = np.ones(P["V"].shape[0])
    elif kind == "w1":
        s = x.sum(0)
    elif kind == "w2":
        s = (x * x).sum(0)
    elif kind.startswith("top"):
        frac = float(kind[3:]) / 100.0
        k = max(1, int(round(frac * x.shape[1])))
        idx = np.argpartition(-x, k, axis=1)[:, :k]
        s = np.zeros(x.shape[1])
        np.add.at(s, idx.ravel(), np.take_along_axis(x, idx, 1).ravel())
    else:
        raise ValueError(kind)
    s = s / s.mean()
    return s


# ------------------------------------------------------------------ codebooks
def fit_levels_lloyd(X, nlev, iters=10, sub=4):
    Xs = X[::sub]
    qs = (np.arange(nlev) + 0.5) / nlev
    L = np.quantile(Xs, qs, axis=0).T.copy()
    for _ in range(iters):
        k = np.empty(Xs.shape, np.int8)
        for i in range(0, Xs.shape[0], 2048):
            k[i:i + 2048] = np.abs(Xs[i:i + 2048, :, None]
                                   - L[None, :, :]).argmin(2)
        for c in range(nlev):
            m = k == c
            cnt = m.sum(0)
            s = np.where(m, Xs, 0.0).sum(0)
            L[:, c] = np.where(cnt > 0, s / np.maximum(cnt, 1), L[:, c])
    L.sort(1)
    return L


def norm_levels(L):
    sc = np.abs(L).max(1)
    return L / np.where(sc > 0, sc, 1.0)[:, None]


def code_of(X, L):
    out = np.empty(X.shape, np.int8)
    for i in range(0, X.shape[0], 2048):
        out[i:i + 2048] = np.abs(X[i:i + 2048, :, None]
                                 - L[None, :, :]).argmin(2)
    return out


def u_of(c, Ln):
    return Ln[np.arange(Ln.shape[0])[None, :], c]


# ------------------------------------------------------------------- decoder
def fit_dec_key(U, V, s=None):
    """weighted per-key least squares: Vhat = theta[0] + U theta[1:].
    Normal equations (16160 rows x 129 cols, well conditioned, 17 MB)."""
    X = np.concatenate([np.ones((U.shape[0], 1)), U], 1)
    w = np.ones(U.shape[0]) if s is None else s
    Xw = X * w[:, None]
    return np.linalg.solve(X.T @ Xw, Xw.T @ V)


def fit_dec_anchor(U, V, Wq, O, nrm, mu, th_key):
    """min_A sum_r ||E_r||^2/nrm_r^2 + mu ||A - A_key||^2  (eq. 4)."""
    X = np.concatenate([np.ones((U.shape[0], 1)), U], 1)
    H = Wq @ X
    Hw = H / nrm[:, None]
    LHS = Hw.T @ Hw + mu * np.eye(X.shape[1])
    RHS = Hw.T @ (O / nrm[:, None]) + mu * th_key
    return np.linalg.solve(LHS, RHS)


def vhat_of(th, U):
    return th[0] + U @ th[1:]


# --------------------------------------------------------------------- encoder
def encode_cd(V, th, c, L, sweeps=3):
    """coordinate descent over the per-channel levels on ||V-b-Au||^2.
    Vhat = b + U A, so u_jd moves the reconstruction along row d of A."""
    A = th[1:]
    b = th[0]
    h = (A * A).sum(1)
    AT = A.T
    U = u_of(c, L)
    nlev = L.shape[1]
    for _ in range(sweeps):
        g = (V - b - U @ A) @ AT
        best = np.full(U.shape, np.inf)
        bu = U.copy()
        bc = c.copy()
        for k in range(nlev):
            v = L[None, :, k]
            dE = -2.0 * (v - U) * g + (v - U) ** 2 * h
            m = dE < best
            best = np.where(m, dE, best)
            bu = np.where(m, v, bu)
            bc = np.where(m, k, bc)
        U = bu
        c = bc
    return c


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    ap.add_argument("--out", default="results/raw/vwriter")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--bits", default="2")
    ap.add_argument("--boost", default="1,2")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cfg", default="", help="skip CV: basis:profile:mu, e.g. WHT:w1:0.1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    d = load_dump(args.dump)
    print(f"dump il={d['il']} nt={d['nt']} keys={d['nmax']} "
          f"scale={float(d['scale']):.10f} ({time.time()-t0:.1f}s)")
    dense = attn_pass(d, d["K"], d["V"], d["Q"])
    W = weights(d)
    print(f"dense reference rms|out| {np.sqrt((dense ** 2).mean()):.4f}  "
          f"|V_j| {np.linalg.norm(d['V'][0], axis=1).min():.3f}.."
          f"{np.linalg.norm(d['V'][0], axis=1).max():.3f}  ({time.time()-t0:.1f}s)")

    bits_list = [int(x) for x in args.bits.split(",")]
    boost_bits = [int(x) for x in args.boost.split(",")]
    even = (np.arange(d["nt"]) % 2) == 0
    odd = ~even
    rm_even = rows_of(even)
    rm_odd = rows_of(odd)
    folds = [(np.arange(d["nt"]) % 4) == f for f in range(4)]

    Kq4 = np.stack([q_blk32(d["K"][h], 4) for h in range(NKV)])
    Vq4 = np.stack([q_blk32(d["V"][h], 4) for h in range(NKV)])
    Vq2b = np.stack([q_blk32(d["V"][h], 2) for h in range(NKV)])

    P = {h: pack(d, W, h) for h in range(NKV)}
    del W                       # pack() keeps the per-head rows it needs
    BASES = {"native": {h: np.eye(NQ) for h in range(NKV)},
             "WHT": {h: wht_R(h + 1) for h in range(NKV)},
             "V-PCA": {h: pca_R(d["V"][h])[0] for h in range(NKV)}}

    rows = []

    def rec(label, fam, vb, errs, note="", top5=None):
        allE = np.concatenate([errs[h]["all"] for h in range(NKV)])
        oddE = np.concatenate([errs[h]["odd"] for h in range(NKV)])
        s = pct(allE)
        r = dict(label=label, fam=fam, v_bytes=vb, mean=s["mean"], p90=s["p90"],
                 p99=s["p99"], worst=s["worst"], odd_mean=pct(oddE)["mean"],
                 even_mean=pct(np.concatenate([errs[h]["even"] for h in range(NKV)]))["mean"],
                 top5=("" if top5 is None else f"{100*float(top5.mean()):.3f}"),
                 head_mean=json.dumps([round(pct(errs[h]["all"])["mean"], 2)
                                       for h in range(NKV)]),
                 note=note)
        rows.append(r)
        print(f"  {label:<44} err {s['mean']:7.3f}%  p90 {s['p90']:6.2f}  "
              f"p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
              f"| odd {r['odd_mean']:6.3f}  top5 {r['top5']:>7}  {vb:5.2f} B"
              f"  [{time.time()-t0:.0f}s]")
        return r

    def errs_of(Vs):
        out = {}
        for h in range(NKV):
            e = err_vhat(Vs[h], P[h])
            out[h] = dict(all=e, odd=e[rm_odd], even=e[rm_even])
        return out

    # =============================================== A. controls
    print("\n== A. controls (K exact, V-only); q4 6.153% / 12.1% recon ==")
    t5 = [err_top(Vq4[h], P[h]) for h in range(NKV)]
    rec("V q4 blk32 (engine)", "control", 72.0, errs_of(Vq4), "must reproduce 6.153",
        np.concatenate(t5))
    t5 = [err_top(Vq2b[h], P[h]) for h in range(NKV)]
    rec("V q2 blk32 (engine)", "control", 40.0, errs_of(Vq2b), "must reproduce 29.132",
        np.concatenate(t5))

    CB = {}
    for tag, R in BASES.items():
        for bits in bits_list:
            if tag != "WHT" and bits != bits_list[0]:
                continue
            t = time.time()
            for h in range(NKV):
                CB[(tag, bits, h)] = fit_levels_lloyd(d["V"][h] @ R[h].T, 1 << bits)
            print(f"   codebook {tag} {bits}-bit fitted [{time.time()-t:.0f}s]")

    def scalar_arm(tag, bits):
        Vs, top5 = {}, []
        for h in range(NKV):
            R = BASES[tag][h]
            L = CB[(tag, bits, h)]
            c = code_of(d["V"][h] @ R.T, L)
            Vs[h] = u_of(c, L) @ R
            top5.append(err_top(Vs[h], P[h]))
        rec(f"V q{bits} scalar {tag}", f"scalar ({tag})",
            NQ * bits / 8.0 + NQ * 8.0 / d["nmax"], errs_of(Vs),
            "per-channel Lloyd + rounding", np.concatenate(top5))

    scalar_arm("native", 2)
    scalar_arm("WHT", 2)
    scalar_arm("V-PCA", 2)
    for bits in bits_list[1:]:
        scalar_arm("WHT", bits)

    # =============================================== B. profile + mu CV
    print("\n== B. decoder CV inside the even tokens: profile x mu (2-bit rounding) ==")
    PROFILES = ["uniform", "w1", "w2", "top5", "top2"]
    MUS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    if args.quick:
        PROFILES = ["uniform", "w1", "top5"]
        MUS = [1e-3, 1e-2, 1e-1, 1.0]
    bestcfg = {}
    cv = {}
    if args.cfg:
        for part in args.cfg.split(","):
            b, p, mu = part.split(":")
            bestcfg[b] = (b, p, float(mu))
        print("   skipped (--cfg): " + "  ".join(
            f"{t} {bestcfg[t][1]} mu={bestcfg[t][2]:g}" for t in bestcfg))
        PROFILES = sorted({c[1] for c in bestcfg.values()})
        MUS = sorted({c[2] for c in bestcfg.values()})
    else:
        # per-head profiles (the weight profile is per head: its own W rows)
        SP = {}
        for tag in ("native", "WHT"):
            for p in PROFILES:
                for f in range(4):
                    tr = folds[(f + 1) % 4] | folds[(f + 2) % 4] | folds[(f + 3) % 4]
                    for h in range(NKV):
                        SP[(tag, p, f, h)] = key_weights(P[h], rows_of(tr), p)

        CODES = {}
        for tag in ("native", "WHT"):
            for h in range(NKV):
                Ln = norm_levels(CB[(tag, 2, h)])
                CODES[(tag, 2, h)] = (code_of(d["V"][h] @ BASES[tag][h].T,
                                              CB[(tag, 2, h)]), Ln)

        for tag in ("native", "WHT"):
            for p in PROFILES:
                for mu in MUS:
                    per_fold = []
                    for f in range(4):
                        tr = folds[(f + 1) % 4] | folds[(f + 2) % 4] | folds[(f + 3) % 4]
                        te = folds[f]
                        acc = []
                        for h in range(NKV):
                            c, Ln = CODES[(tag, 2, h)]
                            U = u_of(c, Ln)
                            tk = fit_dec_key(U, d["V"][h], SP[(tag, p, f, h)])
                            th = fit_dec_anchor(U, d["V"][h], P[h]["Wq"][rows_of(tr)],
                                                P[h]["O"][rows_of(tr)],
                                                P[h]["nrm"][rows_of(tr)], mu, tk)
                            acc.append(err_vhat(vhat_of(th, U), P[h])[rows_of(te)])
                        per_fold.append(100.0 * np.concatenate(acc).mean())
                    cv[(tag, p, mu)] = float(np.mean(per_fold))
                line = " ".join(f"mu{mu:g}:{cv[(tag,p,mu)]:6.3f}" for mu in MUS)
                print(f"   {tag:<6} {p:<8} {line}")
        for tag in ("native", "WHT"):
            keys = [k for k in cv if k[0] == tag]
            bestcfg[tag] = min(keys, key=lambda k: cv[k])
            print(f"   chosen {tag}: profile {bestcfg[tag][1]} mu {bestcfg[tag][2]:g} "
                  f"CV {cv[bestcfg[tag]]:.3f}%")
        CODES = {}
        for tag in ("native", "WHT"):
            for h in range(NKV):
                Ln = norm_levels(CB[(tag, 2, h)])
                CODES[(tag, 2, h)] = (code_of(d["V"][h] @ BASES[tag][h].T,
                                              CB[(tag, 2, h)]), Ln)

    if not cv:
        CODES = {}
        for tag in ("native", "WHT"):
            for h in range(NKV):
                Ln = norm_levels(CB[(tag, 2, h)])
                CODES[(tag, 2, h)] = (code_of(d["V"][h] @ BASES[tag][h].T,
                                              CB[(tag, 2, h)]), Ln)

    # =============================================== C. weighted 2-bit fit
    print("\n== C. 2-bit attention-weighted decoder + lattice encoder (odd test) ==")
    Vs2 = {}
    for tag in ("native", "WHT"):
        _, prof, mu = bestcfg[tag]
        Vs, top5, recon = {}, [], []
        for h in range(NKV):
            V = d["V"][h]
            c, Ln = CODES[(tag, 2, h)]
            s = key_weights(P[h], rm_even, prof)
            for _ in range(args.rounds):
                U = u_of(c, Ln)
                tk = fit_dec_key(U, V, s)
                th = fit_dec_anchor(U, V, P[h]["Wq"][rm_even], P[h]["O"][rm_even],
                                    P[h]["nrm"][rm_even], mu, tk)
                c = encode_cd(V, th, c, Ln, args.sweeps)
            U = u_of(c, Ln)
            tk = fit_dec_key(U, V, s)
            th = fit_dec_anchor(U, V, P[h]["Wq"][rm_even], P[h]["O"][rm_even],
                                P[h]["nrm"][rm_even], mu, tk)
            Vs[h] = vhat_of(th, U)
            top5.append(err_top(Vs[h], P[h]))
            recon.append(float(np.linalg.norm(Vs[h] - V, axis=1).mean() / VNORM))
        rec(f"V q2 weighted {prof} mu={mu:g} + cd {tag}", f"weighted ({tag})",
            NQ * 2 / 8.0 + NQ * 8.0 / d["nmax"], errs_of(Vs),
            f"recon {np.mean(recon):.3f}", np.concatenate(top5))
        Vs2[tag] = Vs

    # =============================================== D. rate scan
    if len(bits_list) > 1:
        print("\n== D. rate scan (WHT, same weighted profile/mu) ==")
        _, prof, mu = bestcfg["WHT"]
        for bits in bits_list:
            Vs, top5 = {}, []
            for h in range(NKV):
                V = d["V"][h]
                L = CB[("WHT", bits, h)]
                Ln = norm_levels(L)
                c = code_of(V @ BASES["WHT"][h].T, L)
                s = key_weights(P[h], rm_even, prof)
                for _ in range(args.rounds):
                    U = u_of(c, Ln)
                    tk = fit_dec_key(U, V, s)
                    th = fit_dec_anchor(U, V, P[h]["Wq"][rm_even], P[h]["O"][rm_even],
                                        P[h]["nrm"][rm_even], mu, tk)
                    c = encode_cd(V, th, c, Ln, args.sweeps)
                U = u_of(c, Ln)
                tk = fit_dec_key(U, V, s)
                th = fit_dec_anchor(U, V, P[h]["Wq"][rm_even], P[h]["O"][rm_even],
                                    P[h]["nrm"][rm_even], mu, tk)
                Vs[h] = vhat_of(th, U)
                top5.append(err_top(Vs[h], P[h]))
            rec(f"V q{bits} weighted lattice WHT", "rate scan",
                NQ * bits / 8.0 + NQ * 8.0 / d["nmax"], errs_of(Vs), "", np.concatenate(top5))
            Vs2[("lat", bits)] = Vs

    # =============================================== E. channel boost
    print("\n== E. query-weighted channel boost: 2-bit base + residual plane ==")
    VB = {}
    for nb in boost_bits:
        for m in (8, 16, 32, 64):
            Vs, top5 = {}, []
            for h in range(NKV):
                V = d["V"][h]
                base = Vs2["WHT"][h]
                s = key_weights(P[h], rm_even, "w1")
                e2 = ((V - base) ** 2)
                imp = (s[:, None] * e2).sum(0)       # query-weighted per channel
                top = np.argsort(-imp)[:m]
                Vh = base.copy()
                for dd in top:
                    col = V[:, dd] - base[:, dd]
                    mu_ = col.mean()
                    rms = float(np.sqrt(((col - mu_) ** 2).mean()))
                    if rms <= 0:
                        continue
                    nlev = 1 << nb
                    qs = (np.arange(nlev) + 0.5) / nlev
                    L = np.quantile(col, qs)
                    for _ in range(8):
                        k = np.abs(col[:, None] - L[None, :]).argmin(1)
                        for ci in range(nlev):
                            mm = k == ci
                            if mm.any():
                                L[ci] = col[mm].mean()
                    k = np.abs(col[:, None] - L[None, :]).argmin(1)
                    Vh[:, dd] = base[:, dd] + L[k]
                Vs[h] = Vh
                top5.append(err_top(Vh, P[h]))
            vb = NQ * 2 / 8.0 + NQ * 8.0 / d["nmax"] + m * nb / 8.0
            rec(f"V q2 boost {nb}bit m={m} (WHT)", "channel boost", vb,
                errs_of(Vs), f"+{m*nb/8:.1f} B over 32.06", np.concatenate(top5))
            VB[(nb, m)] = Vs

    # =============================================== E2. per-head 2/3-bit allocation
    print("\n== E2. per-head bit allocation at a fixed total (weighted decoder + cd) ==")
    for h in range(NKV):
        if ("WHT", 3, h) not in CB:
            CB[("WHT", 3, h)] = fit_levels_lloyd(
                d["V"][h] @ BASES["WHT"][h].T, 8)
    for alloc in ([2, 3, 2, 3, 2, 2, 2, 2], [3, 3, 2, 3, 3, 2, 2, 2]):
        _, prof, mu = bestcfg["WHT"]
        Vs, top5 = {}, []
        for h in range(NKV):
            bits = alloc[h]
            V = d["V"][h]
            L = CB[("WHT", bits, h)]
            Ln = norm_levels(L)
            c = code_of(V @ BASES["WHT"][h].T, L)
            s = key_weights(P[h], rm_even, prof)
            for _ in range(args.rounds):
                U = u_of(c, Ln)
                tk = fit_dec_key(U, V, s)
                th = fit_dec_anchor(U, V, P[h]["Wq"][rm_even], P[h]["O"][rm_even],
                                    P[h]["nrm"][rm_even], mu, tk)
                c = encode_cd(V, th, c, Ln, args.sweeps)
            U = u_of(c, Ln)
            tk = fit_dec_key(U, V, s)
            th = fit_dec_anchor(U, V, P[h]["Wq"][rm_even], P[h]["O"][rm_even],
                                P[h]["nrm"][rm_even], mu, tk)
            Vs[h] = vhat_of(th, U)
            top5.append(err_top(Vs[h], P[h]))
        vb = sum(a * NQ / 8.0 for a in alloc) / NKV + NQ * 8.0 / d["nmax"]
        rec(f"V alloc {''.join(map(str,alloc))} (avg {np.mean(alloc):.2f} bit)",
            "per-head alloc", vb, errs_of(Vs), "2/3-bit mix", np.concatenate(top5))
        VB[("alloc", tuple(alloc))] = Vs

    # =============================================== F. per-head
    print("\n== F. per-head, best weighted 2-bit arm ==")
    tag = min(("native", "WHT"), key=lambda t: cv[bestcfg[t]])
    for h in range(NKV):
        s = pct(err_vhat(Vs2[tag][h], P[h]))
        t5 = 100 * err_top(Vs2[tag][h], P[h]).mean()
        print(f"  kv{h}: mean {s['mean']:7.3f}  p99 {s['p99']:6.2f}  "
              f"worst {s['worst']:6.2f}  top5 {t5:7.3f}")

    # =============================================== G. joint with K q4
    print("\n== G. joint with K q4 (exact attention pass) ==")
    def joint(tag, Vall):
        o = attn_pass(d, Kq4, Vall, d["Q"])
        e = (np.linalg.norm(o - dense, axis=2) / np.linalg.norm(dense, axis=2))
        for nm, mask in (("all", np.ones(d["nt"], bool)), ("odd", odd)):
            s = pct(e[mask].ravel())
            print(f"  K q4 + V {tag:<26} {nm:<4} joint {s['mean']:7.3f}%  "
                  f"p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}   "
                  f"gate 8.139/21.37/42.99")
            if nm == "odd":
                rows.append(dict(label=f"joint K q4 + V {tag} (odd)", fam="joint",
                                 v_bytes=0.0, mean=s["mean"], p90=s["p90"], p99=s["p99"],
                                 worst=s["worst"], odd_mean=s["mean"], even_mean=0.0,
                                 top5="", head_mean="[]",
                                 note="exact attn pass, K q4 blk32, odd tokens only"))
    joint("q4 (control)", Vq4)
    for tag in ("native", "WHT"):
        joint(f"2-bit weighted {tag}", np.stack([Vs2[tag][h] for h in range(NKV)]))
    for bits in bits_list[1:]:
        joint(f"{bits}-bit weighted", np.stack([Vs2[("lat", bits)][h] for h in range(NKV)]))
    for key in [("alloc", (2, 3, 2, 3, 2, 2, 2, 2)),
                ("alloc", (3, 3, 2, 3, 3, 2, 2, 2))]:
        if key in VB:
            joint(f"alloc {''.join(map(str,key[1]))}",
                  np.stack([VB[key][h] for h in range(NKV)]))
    for nb in boost_bits:
        for m in (32, 64):
            if (nb, m) in VB:
                joint(f"q2+{nb}bit m={m}",
                      np.stack([VB[(nb, m)][h] for h in range(NKV)]))

    # =============================================== H. diagnostics
    print("\n== H. diagnostics (2-bit WHT) ==")
    for h in range(3):
        V = d["V"][h]
        c, Ln = CODES[("WHT", 2, h)]
        U = u_of(c, Ln)
        th = fit_dec_anchor(U, V, P[h]["Wq"][rm_even], P[h]["O"][rm_even],
                            P[h]["nrm"][rm_even], bestcfg["WHT"][2],
                            fit_dec_key(U, V, key_weights(P[h], rm_even, bestcfg["WHT"][1])))
        A = th[1:]
        Vhat = vhat_of(th, U)
        print(f"  kv{h}: cond(A) {np.linalg.cond(A):7.1f}  |diag|/|A| "
              f"{np.abs(np.diag(A)).sum()/np.abs(A).sum():.3f}  "
              f"|Vhat| {np.linalg.norm(Vhat,axis=1).min():.2f}.."
              f"{np.linalg.norm(Vhat,axis=1).max():.2f} (|V| {VNORM:.2f})  "
              f"recon {np.linalg.norm(Vhat-V,axis=1).mean()/VNORM:.4f}")

    csv = os.path.join(args.out, "vwriter.csv")
    with open(csv, "w") as fh:
        fh.write("label,family,v_bytes,mean,p90,p99,worst,odd_mean,even_mean,top5,head_mean,note\n")
        for r in rows:
            fh.write("{},{},{:.3f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{},{},{}\n".format(
                r["label"], r["fam"], r["v_bytes"], r["mean"], r["p90"], r["p99"],
                r["worst"], r["odd_mean"], r["even_mean"], r["top5"],
                r["head_mean"].replace(",", ";"), r["note"].replace(",", ";")))
    print(f"\nwrote {csv}   total {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
