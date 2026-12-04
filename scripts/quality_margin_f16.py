#!/usr/bin/env python3
"""Carrier / centre / per-channel-scale / temperature test on the real f16
layer-5 dump (16K).  This is the one place where the pre-quantisation K exists,
so every arm is scored against the true f16 attention, not a q4 surrogate.

Arms: q4 (engine store), mean, binB (position-bin mean), lin (linear position),
calf (attention-mass-weighted mean), scale (K/sigma, q*sigma), and combinations.
Free sidecars only: per-head vectors, no per-key KV bytes.

Outputs results/raw/quality-500k/margin_f16.{json,txt}.
"""
import json
import os
import sys
import time

import numpy as np

OUT = "results/raw/quality-500k"
DUMP = "results/raw/kv16-16k/dump"
HD = 128
NKV = 8
NQ = 32
SCALE = np.float32(1.0 / np.sqrt(HD))
LAMS = [1.0, 1.25, 1.5, 2.0, 3.0]
TOPK = 16


def q4_0(x):
    sh = x.shape
    xb = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 4, 32)
    mx = np.take_along_axis(xb, np.abs(xb).argmax(-1, keepdims=True), -1)
    d = (mx / -8.0).astype(np.float16).astype(np.float32)
    id_ = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.trunc(xb * id_ + 8.5), 0, 15)
    return ((q - 8.0) * d).reshape(sh)


def load():
    k = np.fromfile(f"{DUMP}/l5_k.bin", dtype=np.float16).reshape(-1, NKV, HD)
    v = np.fromfile(f"{DUMP}/l5_v.bin", dtype=np.float16).reshape(-1, NKV, HD)
    q = np.fromfile(f"{DUMP}/l5_q.bin", dtype=np.float32).reshape(96, 24, HD)
    bias = np.fromfile(f"{DUMP}/l5_bias.bin", dtype=np.float32).reshape(96, 24, 1025)
    mask = np.fromfile(f"{DUMP}/l5_mask.bin", dtype=np.float16).reshape(96, -1)
    qpos = np.array([int(np.nonzero(mask[t].astype(np.float32) == 0.0)[0].max())
                     for t in range(96)])
    return k.astype(np.float32), v.astype(np.float32), q, bias, qpos


def bias_tables(bias, qpos, qi, n):
    nq = len(qi)
    out = []
    for kv in range(NKV):
        b = np.empty((nq, 3, n), np.float32)
        for r, t in enumerate(qi):
            dd = qpos[t] - np.arange(n)
            brow = np.minimum(np.maximum(dd, 0), 1024)
            b[r] = bias[t, kv * 3:kv * 3 + 3][:, brow]
        out.append(b)
    mask = np.zeros((nq, n), bool)
    for r, t in enumerate(qi):
        mask[r, :qpos[t] + 1] = True
    return out, mask


def run_arm(kk, vv, qd, qi, btabs, mask, ref_idx=None, qscale=None, carrier=None):
    n = kk.shape[0]
    nq = len(qi)
    top1 = np.full((nq, 24), -np.inf)
    top1i = np.zeros((nq, 24), np.int64)
    top2 = np.full((nq, 24), -np.inf)
    p1 = np.zeros((nq, 24))
    t10 = np.zeros((nq, 24))
    H = np.zeros((nq, 24))
    neff = np.zeros((nq, 24))
    sref = np.zeros((nq, 24, TOPK), np.float32)
    O = np.zeros((nq, 24, HD), np.float32)
    for kv in range(NKV):
        qq = qd[qi, kv * 3:kv * 3 + 3, :].astype(np.float32)
        if qscale is not None:
            qq = qq * qscale[kv][None, None, :]
        S = (qq @ kk[:, kv, :].T) * SCALE
        S += btabs[kv]
        if carrier is not None:
            S += (qd[qi, kv * 3:kv * 3 + 3, :].astype(np.float32) @ carrier[:, kv, :].T)
        S = np.where(mask[:, None, :], S, -np.inf)
        mx = S.max(-1)
        w = np.exp(S - mx[:, :, None])
        z = w.sum(-1)
        O[:, kv * 3:kv * 3 + 3] = np.einsum("hqn,nd->hqd", w / z[:, :, None], vv[:, kv, :])
        am = S.argmax(-1)
        top1i[:, kv * 3:kv * 3 + 3] = am
        top1[:, kv * 3:kv * 3 + 3] = np.take_along_axis(S, am[:, :, None], -1)[:, :, 0]
        S2 = S.copy()
        np.put_along_axis(S2, am[:, :, None], -np.inf, -1)
        top2[:, kv * 3:kv * 3 + 3] = S2.max(-1)
        p1[:, kv * 3:kv * 3 + 3] = np.take_along_axis(w, am[:, :, None], -1)[:, :, 0] / z
        part = np.partition(S, -10, axis=-1)[:, :, -10:]
        t10[:, kv * 3:kv * 3 + 3] = np.exp(part - mx[:, :, None]).sum(-1) / z
        x = S - mx[:, :, None]
        x = np.where(np.isfinite(x), x, 0.0)
        H[:, kv * 3:kv * 3 + 3] = np.log(z) - (w * x).sum(-1) / z
        neff[:, kv * 3:kv * 3 + 3] = z ** 2 / (w * w).sum(-1)
        if ref_idx is not None:
            si = ref_idx[:, kv * 3:kv * 3 + 3, :]
            sref[:, kv * 3:kv * 3 + 3] = np.take_along_axis(S, si, -1)
    return {"top1": top1, "top1i": top1i, "top2": top2, "p1": p1,
            "t10": t10, "H": H, "neff": neff, "sref": sref, "O": O}


def ref_mass(kk, qd, qi, btabs, mask, ref_top, lams, qscale=None, carrier=None):
    nq = len(qi)
    out = {str(l): np.zeros((nq, 24)) for l in lams}
    for kv in range(NKV):
        qq = qd[qi, kv * 3:kv * 3 + 3, :].astype(np.float32)
        if qscale is not None:
            qq = qq * qscale[kv][None, None, :]
        S = (qq @ kk[:, kv, :].T) * SCALE + btabs[kv]
        if carrier is not None:
            S += (qd[qi, kv * 3:kv * 3 + 3, :].astype(np.float32) @ carrier[:, kv, :].T)
        S = np.where(mask[:, None, :], S, -np.inf)
        for l in lams:
            wl = np.exp(l * S - (l * S).max(-1)[:, :, None])
            zl = wl.sum(-1)
            idx = ref_top[:, kv * 3:kv * 3 + 3, None]
            out[str(l)][:, kv * 3:kv * 3 + 3] = np.take_along_axis(wl, idx, -1)[:, :, 0] / zl
    return out


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    k16, v16, qd, bias, qpos = load()
    n = int(qpos.max()) + 1
    k16, v16 = k16[:n], v16[:n]
    qi = np.linspace(0, 95, NQ).astype(np.int64)
    btabs, mask = bias_tables(bias, qpos, qi, n)
    print(f"n={n} nq={NQ} qpos {qpos[qi][0]}..{qpos[qi][-1]} setup {time.time()-t0:.1f}s", flush=True)

    vq = q4_0(v16)
    # reference: true f16 K, engine q4 V (K-only comparison), plus its top-16 idx
    ref = run_arm(k16, vq, qd, qi, btabs, mask)
    ref_idx = np.zeros((NQ, 24, TOPK), np.int64)
    for kv in range(NKV):
        qq = qd[qi, kv * 3:kv * 3 + 3].astype(np.float32)
        S = (qq @ k16[:, kv, :].T) * SCALE + btabs[kv]
        S = np.where(mask[:, None, :], S, -np.inf)
        part = np.argpartition(-S, TOPK - 1, axis=-1)[:, :, :TOPK]
        ref_idx[:, kv * 3:kv * 3 + 3] = part
    ref = run_arm(k16, vq, qd, qi, btabs, mask, ref_idx=ref_idx)
    ref_top = ref["top1i"]
    reps = {}
    q4k = q4_0(k16)
    r4 = run_arm(q4k, vq, qd, qi, btabs, mask, ref_idx=ref_idx)
    reps["q4"] = summarize("q4", ref, r4, q4k, k16)
    print("q4 done", f"{time.time()-t0:.1f}s", flush=True)

    mu = k16.mean(0)
    t = np.arange(n, dtype=np.float64) / max(n - 1, 1)
    tm, tc = t.mean(), t - t.mean()
    den = float((tc * tc).sum())
    lin_b = np.einsum("k,khd->hd", tc, k16) / max(den, 1e-9)
    lin_a = k16.mean(0) - lin_b * tm
    sig = k16.std(0)
    # attention-mass-weighted mean key, fit on even queries
    attn_k = np.zeros((NQ, NKV, HD), np.float32)
    for r, tt in enumerate(qi):
        for kv in range(NKV):
            qq = qd[tt, kv * 3:kv * 3 + 3].astype(np.float32)
            S = (qq @ k16[:, kv, :].T) * SCALE + btabs[kv][r]
            S = np.where(mask[r][None, :], S, -np.inf)
            w = np.exp(S - S.max(-1, keepdims=True))
            p = w / w.sum(-1, keepdims=True)
            attn_k[r, kv] = p.mean(0) @ k16[:n, kv]
    calf = attn_k[np.arange(0, NQ, 2)].mean(0)

    variants = {
        "mean": (k16 - mu[None], None, np.repeat(mu[None], n, 0)),
        "calf": (k16 - calf[None], None, np.repeat(calf[None], n, 0)),
    }
    for Bn in (4, 16, 64):
        c = np.zeros_like(k16)
        for bi in range(Bn):
            lo = (bi * n) // Bn
            hi = ((bi + 1) * n) // Bn
            c[lo:hi] = k16[lo:hi].mean(0)
        variants[f"bin{Bn}"] = (k16 - c, None, c)
        if Bn == 16:
            variants["bin16_scale"] = ((k16 - c) / sig[None], sig, c)
    c = lin_a[None] + lin_b[None] * t[:, None, None]
    variants["lin"] = (k16 - c, None, c)
    variants["scale"] = (k16 / sig[None], sig, None)
    variants["mean_scale"] = ((k16 - mu[None]) / sig[None], sig,
                              np.repeat(mu[None], n, 0))
    for alpha in (0.5, 0.75):
        sa = sig ** alpha
        variants[f"scale_a{alpha}"] = (k16 / sa[None], sa, None)

    for name, (T, qs, car) in variants.items():
        kk = q4_0(T)
        if car is not None:
            kk = kk + car
        r = run_arm(kk, vq, qd, qi, btabs, mask, ref_idx=ref_idx, qscale=qs, carrier=None)
        reps[name] = summarize(name, ref, r, kk, k16, qs=qs)
        print(name, "done", f"{time.time()-t0:.1f}s", flush=True)

    temp = {}
    for arm in ("q4", "mean", "scale", "mean_scale", "bin16"):
        if arm == "q4":
            kk, qs, car = q4_0(k16), None, None
        else:
            T, qs, car = variants[arm]
            kk = q4_0(T)
            if car is not None:
                kk = kk + car
        temp[arm] = {str(l): float(v.mean()) for l, v in
                     ref_mass(kk, qd, qi, btabs, mask, ref_top, LAMS,
                              qscale=qs, carrier=None).items()}
    reps["temperature"] = temp

    json.dump({"n": n, "nq": NQ, "lams": LAMS, "reps": reps},
              open(f"{OUT}/margin_f16.json", "w"), indent=2)

    lines = [f"16K layer-5 f16 reference: {n} keys, {NQ} queries",
             "arm            k_recon%  score_std  score_max  flip%   outK_rel%  outK_p95%  cosK_min  gap_med  gap<e"]
    for name in ("q4", "mean", "bin4", "bin16", "bin64", "lin", "calf",
                 "scale", "scale_a0.5", "scale_a0.75", "mean_scale", "bin16_scale"):
        r = reps[name]
        lines.append(f"{name:<14} {r['k_recon_rel_pct']:>8.3f} {r['score_err_std']:>10.4f} "
                     f"{r['score_err_max']:>10.3f} {100*r['top1_flip_frac']:>6.2f} "
                     f"{r['outK_rel_mean_pct']:>9.3f} {r['outK_rel_p95_pct']:>10.3f} "
                     f"{r['outK_cos_min']:>8.5f} {r['score_gap_median']:>7.3f} {r['gap_lt_err_frac']:>6.3f}")
    lines += ["", "temperature: mass on the f16 top-1 key (mean) under each arm"]
    for arm, cur in temp.items():
        lines.append(f"  {arm:<12} " + "  ".join(f"lam {l}: {v:.4f}" for l, v in cur.items()))
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/margin_f16.txt", "w").write(txt)
    print(txt)
    print(f"done {time.time()-t0:.1f}s")


def summarize(name, ref, r, kk, k16, qs=None):
    a = r["sref"] - r["sref"].mean(-1, keepdims=True)
    b = ref["sref"] - ref["sref"].mean(-1, keepdims=True)
    se = (a - b).ravel()
    eff = kk * qs[None] if qs is not None else kk
    d = r["O"] - ref["O"]
    nr = np.linalg.norm(ref["O"], axis=-1)
    rel = np.linalg.norm(d, axis=-1) / np.maximum(nr, 1e-12)
    cos = (r["O"] * ref["O"]).sum(-1) / np.maximum(
        np.linalg.norm(r["O"], axis=-1) * nr, 1e-12)
    gap = ref["top1"] - ref["top2"]
    estd = float(se.std())
    return {
        "name": name,
        "k_recon_rel_pct": float(100 * np.linalg.norm(eff - k16) / np.linalg.norm(k16)),
        "score_err_std": estd,
        "score_err_max": float(np.abs(se).max()),
        "top1_flip_frac": float((r["top1i"] != ref["top1i"]).mean()),
        "outK_rel_mean_pct": float(100 * rel.mean()),
        "outK_rel_p95_pct": float(100 * np.percentile(rel, 95)),
        "outK_cos_min": float(cos.min()),
        "score_gap_median": float(np.median(gap)),
        "gap_lt_err_frac": float((gap < estd).mean()),
    }


if __name__ == "__main__":
    sys.exit(main())
