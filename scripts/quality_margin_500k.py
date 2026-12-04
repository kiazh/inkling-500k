#!/usr/bin/env python3
"""500K layer-23 retrieval-margin mechanisms on the engine's own Q dump.

Data (CPU only, read-only):
  results/raw/sel-fit/qdump-500k-k.bin       QDMP1, c30 run, slot 7 = layer 23
  results/raw/prefill-chain/kv48-c30-s23.bin q4 K (and V) layer 23, 499,995 keys

The dense reference is the engine's full attention over the far 498,971 keys
(bias exactly 0 there; the last 1,024 relative-bias keys are excluded, as in
quality_500k_geometry.py).  Every mechanism is measured against that reference:

  1. per-query temperature / analytic tau: exact softmax moments at
     lambda in {1, 1.25, 1.5, 2, 3} and a per-query lambda_q = target/std_q.
     The raw score gap is lambda-invariant: temperature cannot change top-1.
  2. ZenMargin: the gap<e headroom (e = the measured q4 score error), the
     top-M score-error correlation, and the flip headroom.
  3. positional carrier: per-head global mean, position-bin means, and a
     linear-in-position carrier.  Free sidecar (B*8*128 f32); no KV byte.
  4. CALFA output-fit: the attention-mass-weighted mean key.
  5. per-channel K whitening: K -> K/sigma, q -> q*sigma (free 4 KB/head).
     The q4 block scale d is the error scale, so d'/d predicts the score-error
     change exactly under the uniform-rounding model.

Outputs results/raw/quality-500k/margin_500k.{json,txt}.
"""
import json
import os
import struct
import sys
import time

import numpy as np

OUT = "results/raw/quality-500k"
QDUMP = "results/raw/sel-fit/qdump-500k-k.bin"
KDIR = "results/raw/prefill-chain"
TAG = "c30"
HD = 128
NKV = 8
SLOT = 7
NQ = 32
CHUNK = 1 << 16
TAU = 1.0 + 0.1 * np.log(500_000 / 8192.0)
SCALE = np.float32(1.0 / np.sqrt(HD)) * np.float32(TAU)
LAMS = [1.0, 1.25, 1.5, 2.0, 3.0]
Q4_ERR_STD = 0.2723
TOPK = 16


def load_q(path, slot):
    b = open(path, "rb").read()
    assert b[0:8] == b"QDMP1\x00\x00\x00", b[0:8]
    g = lambda i: int.from_bytes(b[8 + i * 4:12 + i * 4], "little")
    n_slots, nh, hd, n_tok = g(0), g(1), g(2), g(3)
    ho = 24 + n_slots * 4
    d = np.frombuffer(b[ho:], dtype=np.float32).reshape(n_tok, n_slots, nh, hd)
    return d[:, slot]


class Plane:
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
        self.a = np.memmap(path, dtype=np.uint8, mode="r", offset=off,
                           shape=(NKV, n, 4, 20))

    def deq(self, head, lo, hi):
        rows = np.array(self.a[head, lo:hi])
        d = rows[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
        qs = rows[..., 2:18]
        out = np.empty((hi - lo, 4, 32), dtype=np.float32)
        out[..., 0:16] = (qs & 0x0F).astype(np.float32)
        out[..., 16:32] = (qs >> 4).astype(np.float32)
        return ((out - 8.0) * d[..., None]).reshape(hi - lo, HD)


def bmax(x):
    return np.abs(x.reshape(x.shape[0], 4, 32)).max(-1)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    qd = load_q(QDUMP, SLOT)
    qidx = np.linspace(0, qd.shape[0] - 1, NQ).astype(np.int64)
    q = np.ascontiguousarray(qd[qidx].astype(np.float64))       # [nq,24,128]
    kp = Plane(f"{KDIR}/kv48-{TAG}-s23.bin", "k")
    vp = Plane(f"{KDIR}/kv48-{TAG}-s23.bin", "v")
    far = kp.n - 1024
    print(f"n={kp.n} far={far} nq={NQ} qdump={qd.shape} load {time.time()-t0:.1f}s")

    nl = len(LAMS)
    # per-lambda online softmax moments [nq,24]
    m = np.full((nl, NQ, 24), -np.inf)
    Z = np.zeros((nl, NQ, 24))
    B = np.zeros((nl, NQ, 24))
    C = np.zeros((nl, NQ, 24))
    S2 = np.zeros((nl, NQ, 24))
    # top-16
    tv = np.full((NQ, 24, TOPK), -np.inf)
    ti = np.zeros((NQ, 24, TOPK), np.int64)
    # dense output and attention-weighted mean key
    O = np.zeros((NQ, 24, HD))
    OK = np.zeros((NQ, 24, HD))

    for lo in range(0, far, CHUNK):
        hi = min(lo + CHUNK, far)
        for kv in range(NKV):
            kb = kp.deq(kv, lo, hi)                            # [n,128] X
            vb = vp.deq(kv, lo, hi)
            s = (q[:, kv * 3:kv * 3 + 3] @ kb.T) * SCALE       # [nq,3,n]
            for j in range(3):
                h = kv * 3 + j
                sj = s[:, j]
                # ---- top-k merge
                kk = min(TOPK, hi - lo)
                part = np.argpartition(-sj, kk - 1, axis=1)[:, :kk]
                vals = np.take_along_axis(sj, part, 1)
                cs = np.concatenate([tv[:, h], vals], 1)
                ci = np.concatenate([ti[:, h], part + lo], 1)
                o = np.argsort(-cs, 1)[:, :TOPK]
                tv[:, h] = np.take_along_axis(cs, o, 1)
                ti[:, h] = np.take_along_axis(ci, o, 1)
                # ---- lambda=1 output and moments
                cm = sj.max(1)
                nm = np.maximum(m[0, :, h], cm)
                corr = np.exp(m[0, :, h] - nm)
                w = np.exp(sj - nm[:, None])
                O[:, h] = O[:, h] * corr[:, None] + w @ vb
                OK[:, h] = OK[:, h] * corr[:, None] + w @ kb
                x = sj - nm[:, None]
                Z[0, :, h] = Z[0, :, h] * corr + w.sum(1)
                B[0, :, h] = B[0, :, h] * corr + (w * x).sum(1)
                C[0, :, h] = C[0, :, h] * corr + (w * x * x).sum(1)
                S2[0, :, h] = S2[0, :, h] * corr ** 2 + (w * w).sum(1)
                m[0, :, h] = nm
                # ---- lambda grid
                for li in range(1, nl):
                    lam = LAMS[li]
                    cml = lam * cm
                    nml = np.maximum(m[li, :, h], cml)
                    corr = np.exp(m[li, :, h] - nml)
                    wl = np.exp(lam * sj - nml[:, None])
                    xl = lam * sj - nml[:, None]
                    Z[li, :, h] = Z[li, :, h] * corr + wl.sum(1)
                    B[li, :, h] = B[li, :, h] * corr + (wl * xl).sum(1)
                    C[li, :, h] = C[li, :, h] * corr + (wl * xl * xl).sum(1)
                    S2[li, :, h] = S2[li, :, h] * corr ** 2 + (wl * wl).sum(1)
                    m[li, :, h] = nml
        print(f"  chunk {lo//CHUNK+1}/{(far+CHUNK-1)//CHUNK} {time.time()-t0:.1f}s", flush=True)

    # ---------- geometry and temperature ----------
    rep = {"tag": TAG, "n_keys": int(kp.n), "far": int(far), "nq": NQ,
           "tau": float(TAU), "q4_err_std": Q4_ERR_STD,
           "qpos_rows": [int(qidx[0]), int(qidx[-1])]}
    geo, temp = {}, {}
    srt = np.sort(tv, axis=2)
    gap = tv[:, :, 0] - tv[:, :, 1]
    for li, lam in enumerate(LAMS):
        z = Z[li]; b = B[li]; c = C[li]; s2 = S2[li]
        p1 = np.exp(lam * tv[:, :, 0] - m[li]) / z
        t10 = np.exp(lam * tv[:, :, :10] - m[li, :, :, None]).sum(2) / z
        H = np.log(z) - b / z
        var = c / z - (b / z) ** 2
        neff = z ** 2 / s2
        temp[str(lam)] = {
            "p1_mean": float(p1.mean()), "p1_median": float(np.median(p1)),
            "t10_mean": float(t10.mean()), "H_mean": float(H.mean()),
            "neff_mean": float(neff.mean()), "neff_median": float(np.median(neff)),
            "score_std_mean": float(np.sqrt(np.maximum(var, 0)).mean()),
            "gap_med": float(np.median(lam * gap)),
            "gap_lt_e_frac": float((lam * gap < Q4_ERR_STD * lam).mean()),
        }
    geo["p1_mean"] = float((np.exp(tv[:, :, 0] - m[0]) / Z[0]).mean())
    geo["t10_mean"] = float((np.exp(tv[:, :, :10] - m[0, :, :, None]).sum(2) / Z[0]).mean())
    geo["H_mean"] = float((np.log(Z[0]) - B[0] / Z[0]).mean())
    geo["neff_mean"] = float((Z[0] ** 2 / S2[0]).mean())
    geo["neff_median"] = float(np.median(Z[0] ** 2 / S2[0]))
    geo["gap_median"] = float(np.median(gap))
    geo["gap_p10"] = float(np.percentile(gap, 10))
    geo["gap_lt_e_frac"] = float((gap < Q4_ERR_STD).mean())
    geo["p1_by_head_mean"] = [float(x) for x in
                              (np.exp(tv[:, :, 0] - m[0]) / Z[0]).mean(0)]
    geo["gap_by_head_median"] = [float(x) for x in np.median(gap, 0)]
    rep["geometry"] = geo
    rep["temperature"] = temp

    # per-query analytic tau: lambda_q = target_std / std_q
    std_q = np.sqrt(np.maximum(C[0] / Z[0] - (B[0] / Z[0]) ** 2, 0))
    rep["std_q"] = {"mean": float(std_q.mean()), "p10": float(np.percentile(std_q, 10)),
                    "p90": float(np.percentile(std_q, 90))}
    # trace the N_eff curve for a target; report the lambda distribution implied
    neff_curve = np.array([temp[str(l)]["neff_median"] for l in LAMS])
    rep["neff_curve"] = {str(l): float(v) for l, v in zip(LAMS, neff_curve)}

    # ---------- carriers / scale / CALFA ----------
    # 32K-key sample, all heads, evenly spaced
    n_s = 32768
    sidx = np.linspace(0, far - 1, n_s).astype(np.int64)
    X = np.empty((NKV, n_s, HD), np.float32)
    for h in range(NKV):
        X[h] = kp.deq(h, 0, far)[sidx]
    mu = X.mean(1)                                                    # [8,128]
    sig = X.std(1)                                                    # [8,128]
    # per-bin means and linear fits
    t = np.arange(n_s, dtype=np.float64) / (n_s - 1)
    tm, tc = t.mean(), t - t.mean()
    den = float((tc * tc).sum())
    lin_b = np.einsum("k,hkd->hd", tc, X) / max(den, 1e-9)
    lin_a = X.mean(1) - lin_b * tm
    bins = {}
    for Bn in (4, 16, 64, 256):
        c = np.zeros_like(X)
        for bi in range(Bn):
            lo = (bi * n_s) // Bn
            hi = ((bi + 1) * n_s) // Bn
            c[:, lo:hi] = X[:, lo:hi].mean(1)[:, None, :]
        bins[Bn] = c
    # CALFA: attention-mass-weighted mean key from the dense pass, even queries
    OKn = OK / Z[0][:, :, None]
    calf = OKn[np.arange(0, NQ, 2)].reshape(-1, NKV, 3, HD).mean(2)  # [nfit,8,128]
    calf = calf.mean(0)                                               # [8,128]
    # q for the predicted-error formula: the same 32 queries
    q64 = q                                                           # [nq,24,128]
    # block grids: keys x 4 blocks
    d0 = bmax(X)                                                      # [8,ns,4]
    qb = np.zeros((NQ, NKV, 3, 4))
    for kv in range(NKV):
        for j in range(3):
            qq = q64[:, kv * 3 + j, :] ** 2
            qb[:, kv, j] = qq.reshape(NQ, 4, 32).sum(-1)

    def pred_ratio(T, qscale=None, c=None):
        """Predicted score-error std ratio vs direct, under uniform rounding.
        T [8,ns,128] is the transformed K actually quantized; c is added back
        (constant shift, no effect on error); qscale multiplies q."""
        dT = bmax(T)                                                  # [8,ns,4]
        tot, tot0 = [], []
        for kv in range(NKV):
            for j in range(3):
                w = qb[:, kv, j, :]                                   # [nq,4]
                if qscale is not None:
                    qq = q64[:, kv * 3 + j, :] ** 2 * qscale[kv][None, :] ** 2
                    w = qq.reshape(NQ, 4, 32).sum(-1)
                v0 = (d0[kv][None, :, :] ** 2 * w[:, None, :]).sum(-1)
                v = (dT[kv][None, :, :] ** 2 * w[:, None, :]).sum(-1)
                tot.append(v.mean()); tot0.append(v0.mean())
        return float(np.sqrt(np.mean(tot) / np.mean(tot0)))

    arms = {
        "direct": {"T": X, "qscale": None, "c": None},
        "mean": {"T": X - mu[:, None, :], "qscale": None, "c": mu},
        "lin": {"T": X - (lin_a[:, None, :] + lin_b[:, None, :] * t[None, :, None]),
                "qscale": None, "c": (lin_a[:, None, :] + lin_b[:, None, :] * t[None, :, None])},
        "calf": {"T": X - calf[:, None, :], "qscale": None, "c": calf},
        "scale": {"T": X / sig[:, None, :], "qscale": sig, "c": None},
        "mean_scale": {"T": (X - mu[:, None, :]) / sig[:, None, :],
                       "qscale": sig, "c": mu},
    }
    for Bn, c in bins.items():
        arms[f"bin{Bn}"] = {"T": X - c, "qscale": None, "c": c}
        arms[f"bin{Bn}_scale"] = {"T": (X - c) / sig[:, None, :],
                                  "qscale": sig, "c": c}
    # alpha sweep on the per-channel scale
    for alpha in (0.5, 0.75, 1.0, 1.25):
        s = sig ** alpha
        arms[f"scale_a{alpha}"] = {"T": X / s[:, None, :], "qscale": s, "c": None}

    carrier_rep = {}
    for name, a in arms.items():
        T = a["T"]
        c = a["c"]
        ratio = pred_ratio(T, a["qscale"], c)
        dT = bmax(T)
        # sidecar bytes for the carrier (per layer, all heads, f32)
        if c is None:
            side = 0
        elif c.ndim == 3:
            side = int(c.shape[0] * c.shape[2] * 4)
        else:
            side = int(c.shape[0] * c.shape[1] * 4)
        carrier_rep[name] = {
            "pred_score_std_ratio": ratio,
            "d_mean": float(dT.mean()),
            "d_over_d0": float(dT.mean() / d0.mean()),
            "sidecar_bytes": side,
        }
    rep["carriers"] = carrier_rep
    rep["carrier_stats"] = {
        "mu_norm_by_head": [float(x) for x in np.linalg.norm(mu, axis=1)],
        "sigma_min_med_max": [float(sig.min()), float(np.median(sig)), float(sig.max())],
        "calf_cos_to_mu": [float((calf[h] @ mu[h]) /
                                max(np.linalg.norm(calf[h]) * np.linalg.norm(mu[h]), 1e-12))
                           for h in range(NKV)],
    }

    # ---------- ZenMargin / error-correlation headroom ----------
    # Under the uniform-rounding model, the per-key score error is a zero-mean
    # random variable with std e.  The top-1 flips iff |e_top - e_j| > gap_j for
    # some j; the first-order proxy is the number of keys within e of the top.
    rep["zenmargin"] = {
        "gap_lt_e_frac": geo["gap_lt_e_frac"],
        "gap_p10": geo["gap_p10"],
        "gap_median": geo["gap_median"],
        "within_e_count_median": float(np.median(
            (tv[:, :, 0][:, :, None] - tv[:, :, :TOPK] < Q4_ERR_STD).sum(2))),
        "e_over_gap_median": float(Q4_ERR_STD / geo["gap_median"]),
    }
    # per-head number of candidates within 1 and 2 e of the top
    rep["zenmargin"]["within1_by_head_median"] = [
        float(np.median((tv[:, h, 0][:, None] - tv[:, h, :] < Q4_ERR_STD).sum(1)))
        for h in range(24)]
    rep["zenmargin"]["within2_by_head_median"] = [
        float(np.median((tv[:, h, 0][:, None] - tv[:, h, :] < 2 * Q4_ERR_STD).sum(1)))
        for h in range(24)]

    json.dump(rep, open(f"{OUT}/margin_500k.json", "w"), indent=2)

    lines = [
        f"500K layer-23, {TAG} q4 K, Q=qdump-500k-k slot 7, {NQ} queries, far {far}",
        f"tau {TAU:.4f}, q4 score err std {Q4_ERR_STD:.4f}",
        "",
        f"dense: p1 {geo['p1_mean']:.4f}  t10 {geo['t10_mean']:.4f}  H {geo['H_mean']:.3f}  "
        f"N_eff {geo['neff_mean']:.1f}  gap_med {geo['gap_median']:.3f}  "
        f"gap_p10 {geo['gap_p10']:.3f}  gap<e {geo['gap_lt_e_frac']:.3f}",
        "",
        "temperature (applied on top of tau; ranking and score gap are lambda-invariant):",
        f"{'lam':>5} {'p1':>8} {'t10':>8} {'H':>7} {'N_eff':>8} {'score_std':>9} {'gap*lam':>8}",
    ]
    for lam in LAMS:
        r = temp[str(lam)]
        lines.append(f"{lam:>5} {r['p1_mean']:>8.4f} {r['t10_mean']:>8.4f} "
                     f"{r['H_mean']:>7.3f} {r['neff_mean']:>8.1f} "
                     f"{r['score_std_mean']:>9.4f} {r['gap_med']:>8.3f}")
    lines += ["", "free K-representation levers (uniform-rounding prediction):",
              f"{'arm':<16} {'pred std':>9} {'d/d0':>7} {'sidecar':>9}"]
    for name in ("direct", "mean", "bin4", "bin16", "bin64", "bin256", "lin", "calf",
                 "scale", "mean_scale", "bin16_scale", "bin64_scale",
                 "scale_a0.5", "scale_a0.75", "scale_a1.0", "scale_a1.25"):
        r = carrier_rep[name]
        lines.append(f"{name:<16} {r['pred_score_std_ratio']:>9.4f} {r['d_over_d0']:>7.3f} "
                     f"{r['sidecar_bytes']:>9d}")
    lines += ["", f"ZenMargin: gap<e {geo['gap_lt_e_frac']:.3f}, within-1e median "
              f"{rep['zenmargin']['within_e_count_median']:.1f} of top-{TOPK}, "
              f"e/gap_med {rep['zenmargin']['e_over_gap_median']:.2f}"]
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/margin_500k.txt", "w").write(txt)
    print(txt)
    print(f"done {time.time()-t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
