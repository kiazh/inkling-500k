#!/usr/bin/env python
"""v3 joint probe: K q4 blk32 unchanged + V "mixed 2+2" container (V-PCA basis).

The question: does replacing the engine's V q4 (72 B) with a 2-bit base plus a
second 2-bit plane on the top-m V-PCA coordinates (m/4 B) keep the FULL joint
attention output at or below the engine joint K q4 + V q4 row?

The K side is bit-for-bit the engine reference: op.q_blk32(K, 4), 72 B, and the
score path is untouched.  Only V changes.  V is stored in a per-KV-head PCA
basis R (f16, as the engine would store it), 128 base 2-bit codes + m second-plane
2-bit codes, 4-level per-coordinate clip tables.

Everything is measured on results/raw/kv16-16k/dump against the f16 dense pass,
using the loader / metric / quantiser from scripts/oscar_probe.py (validated
cell-for-cell against the Rust analyzer).  No GPU, no Rust, no engine change.

Usage: python scripts/v3_joint.py [--dump DIR] [--out DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oscar_probe as op  # noqa: E402

NQ, NH, NKV = op.NQ, op.NH, op.NKV
GA, GB = op.GA, op.GB
# fixed Gaussian-ish ratios used by the published second plane (mixed2)
PLANE_RATIOS = (0.4528, 1.510)
BYTES_K_Q4 = 72.0


# ------------------------------------------------------------------ container
def f16(x):
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def fit_base(Yfit, quantise_params=True):
    """Per-coordinate 4-level symmetric clip, fitted on Yfit (op.q_coord_fit)."""
    p = op.q_coord_fit(Yfit, GA, GB)
    if quantise_params:
        p = {k: f16(v) for k, v in p.items()}
    return p


def encode_base(Y, p):
    """4-level code + reconstruction.  Codes 0..3 = {-b,-a,+a,+b}; the decoder is
    mu + sign*level*rms, i.e. exactly the four levels, no dead zone."""
    z = (Y - p["mu"]) / p["rms"]
    big = np.abs(z) > 0.5 * (p["a"] + p["b"])
    lev = np.where(big, p["b"], p["a"])
    pos = z > 0
    code = (pos.astype(np.uint8) << 1) | big.astype(np.uint8)
    rec = p["mu"] + np.where(pos, 1.0, -1.0) * lev * p["rms"]
    return code, rec


def decode_base(code, p):
    big = (code & 1).astype(bool)
    pos = (code >> 1).astype(bool)
    lev = np.where(big, p["b"], p["a"])
    return p["mu"] + np.where(pos, 1.0, -1.0) * lev * p["rms"]


def pack2(code):
    n, d = code.shape
    assert d % 4 == 0
    c = code.reshape(n, d // 4, 4).astype(np.uint8)
    return c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)


def unpack2(buf, d):
    n = buf.shape[0]
    out = np.empty((n, d), dtype=np.uint8)
    out[:, 0::4] = buf & 3
    out[:, 1::4] = (buf >> 2) & 3
    out[:, 2::4] = (buf >> 4) & 3
    out[:, 3::4] = (buf >> 6) & 3
    return out


def fit_plane(res, cols):
    """Second plane: per selected coordinate, 4 levels {+-0.4528, +-1.51}*rms2 + mu2."""
    mu2 = res[:, cols].mean(0)
    rms2 = np.sqrt(((res[:, cols] - mu2) ** 2).mean(0))
    rms2 = np.where(rms2 > 0, rms2, 1.0)
    return {"cols": np.asarray(cols), "mu2": f16(mu2), "rms2": f16(rms2)}


def encode_plane(res, q):
    Y = res[:, q["cols"]]
    z = (Y - q["mu2"]) / q["rms2"]
    big = np.abs(z) > 0.5 * (PLANE_RATIOS[0] + PLANE_RATIOS[1])
    lev = np.where(big, PLANE_RATIOS[1], PLANE_RATIOS[0])
    pos = z > 0
    code = (pos.astype(np.uint8) << 1) | big.astype(np.uint8)
    rec = q["mu2"] + np.where(pos, 1.0, -1.0) * lev * q["rms2"]
    return code, rec


def encode_v(Vh, m, fit_idx, R):
    """Full V container for one KV head, in the R basis.

    Returns (rot_recon, info).  Order of operations is exactly what the engine
    would do: Y = V R^T, fit base on Y[fit_idx], encode base over all keys,
    residual r = Y - base, select the m coords with the largest mean r^2,
    fit/encode a 4-level plane on those coords, decode = base + plane.
    """
    Y = Vh @ R.T
    p = fit_base(Y[fit_idx])
    code, base = encode_base(Y, p)
    res = Y - base
    imp = (res * res).mean(0)
    cols = np.sort(np.argsort(-imp)[:m])  # canonical ascending order: the mask alone
    q = fit_plane(res, cols)             # determines the plane code order
    pcode, prec = encode_plane(res, q)
    rec = base.copy()
    rec[:, q["cols"]] += prec
    # container round-trip: pack/unpack, then decode from the table alone
    assert np.array_equal(unpack2(pack2(code), 128), code)
    rec_p = decode_base(unpack2(pack2(code), 128), p)
    pdec = np.where(
        (unpack2(pack2(pcode), m) >> 1).astype(bool), 1.0, -1.0
    ) * np.where((unpack2(pack2(pcode), m) & 1).astype(bool),
                 PLANE_RATIOS[1], PLANE_RATIOS[0]) * q["rms2"] + q["mu2"]
    rec_p[:, q["cols"]] += pdec
    info = dict(
        p=p, q=q,
        bytes_base=128 * 2 / 8.0,
        bytes_plane=m * 2 / 8.0,
        bytes_table=128 * 8.0 + m * 4.0,
        bytes_mask=16.0,
        bytes_rot=128 * 128 * 2.0,
        sse_before=float((Y ** 2).sum()),
        sse_base=float((res ** 2).sum()),
        sse_after=float(((Y - rec) ** 2).sum()),
        rec_error=float(np.abs(rec - rec_p).max()),
    )
    return rec, info


# --------------------------------------------------------------------- metric
def summ(err, cos, tokens=None):
    e = err.ravel()
    s = np.sort(e)
    n = len(s)
    wi = int(np.argmax(e))
    t = tokens[wi // NH] if tokens is not None else wi // NH
    return dict(mean=float(e.mean()), cos=float(cos.mean()),
                p90=float(100 * s[int(round((n - 1) * 0.90))]),
                p99=float(100 * s[int(round((n - 1) * 0.99))]),
                worst=float(100 * s[-1]), worst_t=int(t), worst_h=wi % NH)


def metrics(out, dense):
    return op.metrics(out, dense)


def err_cos(out, dense):
    m = metrics(out, dense)
    return m["err"], m["cos"]


def concentration(d, W, Vrot, Vhat, R, tag):
    """Per-key decomposition of the V output error, in the rotated basis, under
    the arm's own weights W (shape nt,NH,nmax)."""
    nt = d["nt"]
    num_t = white = top1w = top8w = top1c = 0.0
    Ej = np.zeros(d["nmax"])
    dv_norm = 0.0
    for kv in range(NKV):
        dV = Vhat[kv] - Vrot[kv]
        dv2 = (dV * dV).sum(1)
        dv_norm += float(dv2.sum())
        for j3 in range(3):
            h = kv * 3 + j3
            w = W[:, h, :]
            tot = w @ dV
            num_t += float((tot * tot).sum())
            white += float(((w * w) @ dv2).sum())
            rows = np.arange(nt)
            j1 = w.argmax(1)
            v1 = w[rows, j1][:, None] * dV[j1]
            top1w += float((v1 * v1).sum())
            idx = np.argsort(-w, axis=1)[:, :8]
            w8 = np.take_along_axis(w, idx, 1)
            v8 = np.einsum("tj,tjd->td", w8, dV[idx])
            top8w += float((v8 * v8).sum())
            contrib = (w * w) * dv2[None, :]
            jc = contrib.argmax(1)
            vc = w[rows, jc][:, None] * dV[jc]
            top1c += float((vc * vc).sum())
            Ej += dv2 * (w * w).sum(0)
    share = np.sort(Ej)[::-1] / max(Ej.sum(), 1e-300)
    cum = np.cumsum(share)
    n1 = max(1, int(round(0.01 * len(share))))
    n10 = max(1, int(round(0.10 * len(share))))
    n50 = int(np.searchsorted(cum, 0.50)) + 1
    n90 = int(np.searchsorted(cum, 0.90)) + 1
    print(f"       [{tag}] V recon rel {np.sqrt(dv_norm / max(sum(float((Vrot[k]**2).sum()) for k in range(NKV)), 1e-300)):.4f}  "
          f"top1(w) {top1w/num_t:.3f}  top8(w) {top8w/num_t:.3f}  top1(contrib) {top1c/num_t:.3f}  "
          f"measured/white {num_t/max(white,1e-300):.1f}x  key-E: top1% {share[:n1].sum():.3f} "
          f"top10% {share[:n10].sum():.3f}  n50 {n50}  n90 {n90}  max key {int(Ej.argmax())} ({share[0]:.3f})")
    return dict(num_t=num_t, white=white, top1w=top1w / num_t, top8w=top8w / num_t,
                top1c=top1c / num_t, ratio=num_t / max(white, 1e-300),
                key_top1pct=float(share[:n1].sum()), key_top10pct=float(share[:n10].sum()),
                key_n50=n50, key_n90=n90, key_max=int(Ej.argmax()), key_max_share=float(share[0]))


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    ap.add_argument("--out", default="results/raw/v3-joint")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    d = op.load_dump(args.dump)
    nt, nmax = d["nt"], d["nmax"]
    print(f"dump il={d['il']} nt={nt} n_kv_tensor={d['nkv_t']} valid={d['VALID'].min()}..{d['VALID'].max()} "
          f"nmax={nmax} scale={float(d['scale']):.10f} kv={'f16' if d['f16kv'] else 'q4_0'}")

    dense = op.attn_pass(d, d["K"], d["V"], d["Q"])
    print(f"dense reference: rms|out| {np.sqrt((dense**2).mean()):.4f}")

    Kq4 = np.stack([op.q_blk32(d["K"][h], 4) for h in range(NKV)])
    Vq4 = np.stack([op.q_blk32(d["V"][h], 4) for h in range(NKV)])
    fit_idx = np.arange(0, nmax, 8)

    base = op.attn_pass(d, Kq4, Vq4, d["Q"])
    err0, cos0 = err_cos(base, dense)
    s0 = summ(err0, cos0)
    print(f"\nreference joint K q4 + V q4 (144 B): mean {100*s0['mean']:.4f}%  cos {s0['cos']:.7f}  "
          f"p90 {s0['p90']:.3f}  p99 {s0['p99']:.3f}  worst {s0['worst']:.3f} (t{s0['worst_t']},h{s0['worst_h']})")
    print(f"  (published: 8.139 / p90 13.29 / p99 21.37 / worst 42.99 (62,11))")

    rows = []
    errs = {"q4": err0}
    mets = {"q4": (err0, cos0)}

    def run(label, Vrot, Vout, vb, note, err_map=None):
        t = time.time()
        out = op.attn_pass(d, Kq4, Vrot, d["Q"], Vout)
        e, c = err_cos(out, dense)
        s = summ(e, c)
        s.update(label=label, note=note, k_bytes=BYTES_K_Q4, v_bytes=vb,
                 tot=BYTES_K_Q4 + vb)
        rows.append(s)
        if err_map is not None:
            errs[err_map] = e
            mets[err_map] = (e, c)
        print(f"  {label:<30} mean {100*s['mean']:7.4f}%  cos {s['cos']:.7f}  p90 {s['p90']:6.3f}  "
              f"p99 {s['p99']:6.3f}  worst {s['worst']:6.3f} (t{s['worst_t']},h{s['worst_h']})  "
              f"{BYTES_K_Q4+vb:6.2f} B  [{time.time()-t:.1f}s]")
        return s

    # ---------------- build the three containers
    print("\n== V containers (V-PCA basis, f16 R and f16 tables, packed codes) ==")
    arms = {}
    sel32 = None
    for m in (32, 48, 64):
        t0 = time.time()
        Vrot, Vunrot, infos, Rs = [], [], [], []
        for h in range(NKV):
            R, lam = op.pca_R(d["V"][h])
            R = f16(R)
            rec, info = encode_v(d["V"][h], m, fit_idx, R)
            Vrot.append(rec)
            Vunrot.append(rec @ R)
            infos.append(info)
            Rs.append(R)
        vt = np.stack(Vrot)
        arms[m] = dict(Vrot=vt, Vunrot=np.stack(Vunrot), R=np.stack(Rs), info=infos)
        b0 = infos[0]
        side = b0["bytes_table"] + 16.0 + b0["bytes_rot"]
        vb = b0["bytes_base"] + b0["bytes_plane"]
        sel_here = set(int(c) for c in infos[0]["q"]["cols"])
        if m == 32:
            sel32 = sel_here
        print(f"  m={m:2d}: codes {b0['bytes_base']:.1f}+{b0['bytes_plane']:.1f}={vb:.1f} B  "
              f"side table+mask+R {side:.0f} B  side/key@500K {side/500114:.3f}  "
              f"side/key@dump {side/nmax:.3f}  "
              f"V recon SSE removed {1-infos[0]['sse_after']/infos[0]['sse_base']:.3f} of residual  "
              f"container decode max|d| {max(i['rec_error'] for i in infos):.1e}  [{time.time()-t0:.1f}s]")
        a = np.mean([i["p"]["a"] for i in infos])
        bb = np.mean([i["p"]["b"] for i in infos])
        mu2 = np.mean([np.abs(i["q"]["mu2"]).mean() for i in infos])
        print(f"        table means: base a {a:.4f} b {bb:.4f} | plane |mu2| {mu2:.4e}  "
              f"selected coords nested in m=32 set: {len(sel_here & sel32)}/{len(sel32)}")

    # ---------------- V-only validation (K exact)
    print("\n== V only (K exact): container vs the published rows ==")
    for m in (32, 48, 64):
        out = op.attn_pass(d, d["K"], arms[m]["Vrot"], d["Q"], arms[m]["R"])
        e, c = err_cos(out, dense)
        s = summ(e, c)
        vb = 32.0 + m / 4.0
        print(f"  V m={m:2d}  mean {100*s['mean']:7.4f}%  cos {s['cos']:.7f}  p99 {s['p99']:6.3f}  "
              f"worst {s['worst']:6.3f} (t{s['worst_t']},h{s['worst_h']})  {vb:.1f} B")
    # published reference needs the double-precision basis/table path
    for m in (32, 64):
        Vmx = np.stack([op.mixed2(d["V"][h], op.pca_R(d["V"][h])[0], None, m) for h in range(NKV)])
        out = op.attn_pass(d, d["K"], Vmx, d["Q"])
        e, c = err_cos(out, dense)
        s = summ(e, c)
        print(f"  [repro] op.mixed2 m={m:2d}  mean {100*s['mean']:7.4f}%  cos {s['cos']:.7f}  "
              f"p99 {s['p99']:6.3f}  worst {s['worst']:6.3f}")

    # ---------------- joint gate
    print("\n== JOINT: K q4 blk32 (engine, unchanged) + V container ==")
    for m in (32, 48, 64):
        vb = 32.0 + m / 4.0
        note = (f"V base 2b + plane m={m} in V-PCA basis; codes {vb:.1f} B, "
                f"side/key@500K {(128*8+m*4+16+128*128*2)/500114:.3f} B")
        run(f"K q4 + V mixed m={m}", arms[m]["Vrot"], arms[m]["R"], vb, note, err_map=f"m{m}")
        # fold gate: un-rotated reconstruction path must equal the R^T-on-output path
        out_flat = op.attn_pass(d, Kq4, arms[m]["Vunrot"], d["Q"])
        out_rot = op.attn_pass(d, Kq4, arms[m]["Vrot"], d["Q"], arms[m]["R"])
        cs = float((out_flat * out_rot).sum() / np.sqrt((out_flat ** 2).sum() * (out_rot ** 2).sum()))
        print(f"       fold gate m={m}: cos {cs:.12f}  max|d| {np.abs(out_flat-out_rot).max():.2e}")

    # ---------------- gate verdict
    print("\n== GATE (vs measured joint q4 row) ==")
    for m in (32, 48, 64):
        s = [r for r in rows if r["label"] == f"K q4 + V mixed m={m}"][0]
        checks = [("mean", s["mean"], s0["mean"]), ("p99", s["p99"], s0["p99"]),
                  ("worst", s["worst"], s0["worst"])]
        ok = all(v <= r for _, v, r in checks)
        txt = "  ".join(
            (f"{n} {100*v:.4f} vs {100*r:.4f} ({'+' if v>r else ''}{100*(v-r):.4f})"
             if n == "mean" else
             f"{n} {v:.3f} vs {r:.3f} ({'+' if v>r else ''}{v-r:.3f})")
            for n, v, r in checks)
        print(f"  m={m:2d}: {'PASS' if ok else 'FAIL'}  {txt}")

    # ---------------- tail structure
    print("\n== TAIL: baseline top-10 (t,h) and the arm's error at those points ==")
    flat = err0.ravel()
    top = np.argsort(-flat)[:10]
    print("   (t,h)   q4 err   " + "  ".join(f"m={m}" for m in (32, 48, 64)))
    for p in top:
        t, h = int(p // NH), int(p % NH)
        vals = "  ".join(f"{100*errs[f'm{m}'][t,h]:7.3f}" for m in (32, 48, 64))
        print(f"  ({t:2d},{h:2d}) {100*flat[p]:7.3f}   {vals}")
    print("   arm top-3:")
    for m in (32, 48, 64):
        e = errs[f"m{m}"].ravel()
        ix = np.argsort(-e)[:3]
        print(f"   m={m:2d}: " + "  ".join(
            f"(t{int(i//NH)},h{int(i%NH)}) {100*e[i]:.3f} [q4 {100*flat[i]:.3f}]" for i in ix))

    # ---------------- why the tail: error-vector decomposition at the top points
    print("\n== error vectors: is the tail a K+V cancellation that the V cut breaks? ==")
    outK = op.attn_pass(d, Kq4, d["V"], d["Q"])
    outVq4 = op.attn_pass(d, d["K"], Vq4, d["Q"])
    outVm = op.attn_pass(d, d["K"], arms[64]["Vrot"], d["Q"], arms[64]["R"])
    dK = outK - dense
    dVq4 = outVq4 - dense
    dVm = outVm - dense
    dJq4 = base - dense
    dJm = op.attn_pass(d, Kq4, arms[64]["Vrot"], d["Q"], arms[64]["R"]) - dense
    # aggregate correlation of the two one-sided error fields
    na = np.sqrt((dK ** 2).sum(-1))
    nb = np.sqrt((dVq4 ** 2).sum(-1))
    cs = (dK * dVq4).sum(-1) / np.maximum(na * nb, 1e-300)
    wgt = na * nb
    print(f"  cos(e_K, e_Vq4) over 2304 pairs: unweighted mean {cs.mean():+.3f}  "
          f"norm-weighted {float((cs*wgt).sum()/wgt.sum()):+.3f}  "
          f"(positive = errors add, negative = cancel)")
    print("   (t,h)  q4joint  Konly  Vq4only  cos(K,Vq4)  ||K+Vq4||  Vm64only  cos(K,Vm64)  ||K+Vm64||")
    for p in top[:10]:
        t, h = int(p // NH), int(p % NH)
        def rel(v):
            return 100 * np.linalg.norm(v[t, h]) / max(np.linalg.norm(dense[t, h]), 1e-300)
        c1 = float((dK[t, h] * dVq4[t, h]).sum() / max(np.linalg.norm(dK[t, h]) * np.linalg.norm(dVq4[t, h]), 1e-300))
        c2 = float((dK[t, h] * dVm[t, h]).sum() / max(np.linalg.norm(dK[t, h]) * np.linalg.norm(dVm[t, h]), 1e-300))
        print(f"  ({t:2d},{h:2d}) {rel(dJq4):7.3f} {rel(dK):7.3f} {rel(dVq4):8.3f} {c1:+11.3f} "
              f"{rel(dK+dVq4):11.3f} {rel(dVm):10.3f} {c2:+12.3f} {rel(dK+dVm):11.3f}")
    print(f"  aggregate ||e_K+e_V|| / ||e_joint||: q4 {float(np.linalg.norm(dK+dVq4)/np.linalg.norm(dJq4)):.3f}  "
          f"m64 {float(np.linalg.norm(dK+dVm)/np.linalg.norm(dJm)):.3f}  (1.0 = linear superposition)")

    print("\n== per-key error concentration (V error, arm's own softmax weights) ==")
    Wd = op.weights(d)
    Wq4 = op.weights(d, Kq4)
    Vrot_dense = np.stack([d["V"][h] @ arms[64]["R"][h].T for h in range(NKV)])
    Vrot_q4 = np.stack([Vq4[h] @ arms[64]["R"][h].T for h in range(NKV)])
    print("  q4 V, dense weights (published 0.525 / 0.626 / 221x):")
    conc = {}
    conc["q4_denseW"] = concentration(d, Wd, Vrot_dense, Vrot_q4, arms[64]["R"], "V q4, dense W")
    print("  q4 V, K q4 weights (the joint's own weights):")
    conc["q4"] = concentration(d, Wq4, Vrot_dense, Vrot_q4, arms[64]["R"], "V q4, Kq4 W")
    for m in (32, 48, 64):
        conc[f"m{m}"] = concentration(d, Wq4, Vrot_dense, arms[m]["Vrot"], arms[m]["R"], f"V mixed m={m}")

    # ---------------- held-out split
    print("\n== HELD-OUT SPLIT (odd/even query tokens; K/V calibration unchanged) ==")
    splits = {"full": np.arange(nt), "odd": np.arange(1, nt, 2), "even": np.arange(0, nt, 2)}
    split_rows = []
    for name, idx in splits.items():
        for arm in ["q4"] + [f"m{m}" for m in (32, 48, 64)]:
            e, c = mets[arm]
            s = summ(e[idx], c[idx], tokens=idx)
            split_rows.append(dict(split=name, arm=arm, **s))
            print(f"  {name:<4} {arm:<4} mean {100*s['mean']:7.4f}%  cos {s['cos']:.7f}  "
                  f"p90 {s['p90']:6.3f}  p99 {s['p99']:6.3f}  worst {s['worst']:6.3f} "
                  f"(t{s['worst_t']},h{s['worst_h']})  n={len(idx)*NH}")

    # paired delta vs q4, and tail specificity
    print("\n== does the V cut add tail or shift everything? (paired per (t,h)) ==")
    for m in (32, 48, 64):
        delta = errs[f"m{m}"] - err0
        dflat = delta.ravel()
        top_mask = np.zeros(flat.size, bool)
        top_mask[top[:max(1, int(round(0.01 * flat.size)))]] = True
        print(f"  m={m:2d}: delta mean {100*dflat.mean():+.4f}  p99 {100*np.sort(dflat)[int(round(.99*(len(dflat)-1)))]:+.4f}  "
              f"max {100*dflat.max():+.4f} (t{int(dflat.argmax()//NH)},h{int(dflat.argmax()%NH)})  "
              f"improved {100*(delta<0).mean():.1f}% of points  "
              f"delta on q4 top1% {100*dflat[top_mask].mean():+.4f} vs rest {100*dflat[~top_mask].mean():+.4f}")

    # ---------------- csv + json
    csv = os.path.join(args.out, "v3-joint.csv")
    with open(csv, "w") as fh:
        fh.write("label,mean,cos,p90,p99,worst,worst_t,worst_h,k_bytes,v_bytes,tot,note\n")
        for r in rows:
            fh.write("{},{:.5f},{:.7f},{:.5f},{:.5f},{:.5f},{},{},{:.3f},{:.3f},{:.3f},{}\n".format(
                r["label"], r["mean"], r["cos"], r["p90"], r["p99"], r["worst"],
                r["worst_t"], r["worst_h"], r["k_bytes"], r["v_bytes"], r["tot"],
                r["note"].replace(",", ";")))
    with open(os.path.join(args.out, "v3-joint.json"), "w") as fh:
        json.dump(dict(rows=rows, split=split_rows, conc=conc,
                       beta_note="all errors x100 are percent; cos is the mean cosine"),
                  fh, indent=1, default=float)
    print(f"\nwrote {csv}  total {time.time()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
