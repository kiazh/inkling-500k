#!/usr/bin/env python
"""Hot/cold KV precision probe (CPU, numpy only).

Shape under test: exact q4 for the top h% of keys by attention mass, 2-bit
per-channel fit for the cold tail (WHT for V), everything else identical to
scripts/oscar_probe.py.

Instrument: results/raw/kv16-16k/dump (layer 5, 96 query tokens, 16160 valid
keys, 8 KV heads, 24 query heads, 128 dims, f16 K/V).  The metric, the dump
reader, the q4_0 dequant and the xorshift WHT are imported from oscar_probe so
the q4 joint control reproduces the Rust analyzer exactly.

Sets:
  * oracle-werr : per (query token, KV head), rank keys by the measured cold-V
                  error energy  sum_a w[a,j]^2 * ||Vcold[j]-V[j]||^2.
  * oracle-wv   : per (query token, KV head), rank keys by output energy
                  sum_a w[a,j]^2 * ||V[j]||^2  (the |w|*||v|| form).
  * oracle-cold : oracle-wv ranked by the COLD-pass weights (the ranking a
                  two-pass kernel can actually compute).
  * static      : one hot list per (KV head), top h% by mean attention mass
                  over the EVEN query tokens (odd tokens are held out).
  * static-werr : same, ranked by mean cold-V error energy over even tokens.
  * random      : control, same size, fixed RNG.
A hot set is per (query token, KV head) because the 3 query heads of a KV head
share the same K/V rows; ranking is aggregated over those 3 heads.

Cold tail: per-channel 2-bit fit (mu, rms, a, b) fitted on EVEN key rows only;
evaluated on all keys, with the odd-key reconstruction reported separately.
K stays in the native basis; V is quantised in the WHT basis and un-rotated.

Usage:
  python scripts/hotcold_probe.py --dump results/raw/kv16-16k/dump \
      --out results/raw/hotcold
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oscar_probe as op

NQ, NH, NKV = op.NQ, op.NH, op.NKV


# --------------------------------------------------------------------- helpers
def softmax3(s):
    s = s - s.max(1, keepdims=True)
    w = np.exp(s)
    return w / w.sum(1, keepdims=True)


def errs(out, dense):
    return op.metrics(out, dense)["err"]  # (nt, NH)


def summarize_err(e, tok=None, tag=""):
    if tok is not None:
        e = e[tok]
    f = e.ravel()
    s = np.sort(f)
    i90 = int(np.round((len(s) - 1) * 0.90))
    i99 = int(np.round((len(s) - 1) * 0.99))
    return dict(tag=tag, n=int(len(f)), mean=100 * float(f.mean()),
                p90=100 * float(s[i90]), p99=100 * float(s[i99]),
                worst=100 * float(s[-1]))


def hot_mask_static(score, k):
    m = np.zeros(score.shape, dtype=bool)
    for kv in range(NKV):
        idx = np.argpartition(-score[kv], k)[:k]
        m[kv, idx] = True
    return m


def build_cold(d, wr, even):
    Kc = np.empty_like(d["K"])
    Vc = np.empty_like(d["V"])
    num_o = den_o = 0.0
    odd = ~even
    for kv in range(NKV):
        Kh = d["K"][kv]
        p = op.q_coord_fit(Kh[even])
        Kc[kv] = op.q_coord(Kh, p)
        Y = d["V"][kv] @ wr[kv].T
        pv = op.q_coord_fit(Y[even])
        Vc[kv] = op.q_coord(Y, pv) @ wr[kv]
        dv = Vc[kv][odd] - d["V"][kv][odd]
        num_o += float((dv * dv).sum())
        den_o += float((d["V"][kv][odd] ** 2).sum())
    return Kc, Vc, float(np.sqrt(num_o / max(den_o, 1e-300)))


def static_mix(d, Kc, Vc, Kh, Vh, mask):
    K = np.where(mask[:, :, None], Kh, Kc)
    V = np.where(mask[:, :, None], Vh, Vc)
    return K, V


def eval_mix(d, K, V, dense):
    return errs(op.attn_pass(d, K, V, d["Q"]), dense)


def eval_oracle(d, Kc, Vc, Kh, Vh, S0, rank_imp, dense, frac=None, mask=None):
    """Per (query token, KV head) hot set; exact mixed-precision output.

    rank_imp: (nt, 8, nmax) importance.  frac: hot fraction of the VALID keys
    per query; or pass a static mask directly for the correctness gate."""
    nt = d["nt"]
    out = np.empty((nt, NH, NQ))
    scale = float(d["scale"])
    for t in range(nt):
        valid = int(d["VALID"][t])
        for kv in range(NKV):
            if mask is not None:
                hot = np.flatnonzero(mask[kv, :valid])
            else:
                k = max(1, min(valid, int(round(frac * valid))))
                imp = rank_imp[t, kv, :valid]
                hot = np.argpartition(-imp, k - 1)[:k]
            s = S0[t, 3 * kv:3 * kv + 3, :valid].copy()
            q = d["Q"][t, 3 * kv:3 * kv + 3, :]
            ds = scale * (q @ (Kh[kv, hot] - Kc[kv, hot]).T)
            s[:, hot] += ds
            w = softmax3(s)
            o = w @ Vc[kv, :valid]
            o += w[:, hot] @ (Vh[kv, hot] - Vc[kv, hot])
            out[t, 3 * kv:3 * kv + 3, :] = o
    return errs(out, dense)


def cold_weights(d, S0):
    """(nt, 8, nmax) sum of squared cold-pass softmax weights over the 3 q heads."""
    nt, nmax = d["nt"], d["nmax"]
    w2 = np.empty((nt, NKV, nmax))
    neg = np.where(d["MASK"], 0.0, -np.inf)
    for t in range(nt):
        for kv in range(NKV):
            s = S0[t, 3 * kv:3 * kv + 3, :] + neg[t]
            w2[t, kv] = (softmax3(s) ** 2).sum(0)
    return w2


def recall(d, W, w2s, dve, mask, tok):
    """Attention-mass recall and cold-V error-energy recall of a static mask."""
    msum = W.reshape(d["nt"], NKV, 3, d["nmax"]).sum(2)  # (nt,8,nmax)
    ee = w2s * dve[None]
    num_m = den_m = num_e = den_e = 0.0
    for t in tok:
        for kv in range(NKV):
            num_m += float(msum[t, kv, mask[kv]].sum())
            den_m += float(msum[t, kv].sum())
            num_e += float(ee[t, kv, mask[kv]].sum())
            den_e += float(ee[t, kv].sum())
    return num_m / den_m, num_e / den_e


def recall_dist(d, w2s, dve, mask, tok):
    """Per (query token, KV head) cold-V error-energy recall of a mask."""
    ee = w2s * dve[None]
    r = []
    for t in tok:
        for kv in range(NKV):
            den = float(ee[t, kv].sum())
            r.append(float(ee[t, kv, mask[kv]].sum()) / max(den, 1e-300))
    return np.array(r)


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    ap.add_argument("--out", default="results/raw/hotcold")
    ap.add_argument("--fracs", default="0.02,0.05,0.10,0.20")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fracs = [float(x) for x in args.fracs.split(",")]
    t_start = time.time()
    d = op.load_dump(args.dump)
    nt, nmax = d["nt"], d["nmax"]
    print(f"dump il={d['il']} nt={nt} nmax={nmax} valid={d['VALID'].min()}..{d['VALID'].max()} "
          f"kv={'f16' if d['f16kv'] else 'q4_0'} scale={float(d['scale']):.10f}", flush=True)

    even_tok = np.arange(0, nt, 2)
    odd_tok = np.arange(1, nt, 2)
    even_key = np.arange(0, nmax, 2)
    print(f"held-out: hot/static selected on even queries ({len(even_tok)}), metric on odd "
          f"queries ({len(odd_tok)}); cold codebook fit on even key rows ({len(even_key)})", flush=True)

    t0 = time.time()
    dense = op.attn_pass(d, d["K"], d["V"], d["Q"])
    print(f"dense f16 reference {time.time()-t0:.1f}s rms|out| {np.sqrt((dense**2).mean()):.4f}", flush=True)

    # ---------------- quantisers
    t0 = time.time()
    Kq4 = np.stack([op.q_blk32(d["K"][h], 4) for h in range(NKV)])
    Vq4 = np.stack([op.q_blk32(d["V"][h], 4) for h in range(NKV)])
    wr = [op.wht_R(h + 1) for h in range(NKV)]
    Kc, Vc, vrec_odd = build_cold(d, wr, even_key)
    print(f"quantisers {time.time()-t0:.1f}s   cold V held-out odd-key recon {vrec_odd:.4f}  "
          f"bytes cold {2*op.bytes_coord(2, nmax):.3f} B hot {2*op.bytes_blk(4):.3f} B", flush=True)

    rows = []

    def add(tag, e, tok, frac, mode, note=""):
        s = summarize_err(e, tok, tag)
        s.update(frac=frac, mode=mode,
                 cold=2 * op.bytes_coord(2, nmax),
                 hot=2 * op.bytes_blk(4),
                 note=note)
        rows.append(s)
        print(f"  {tag:<32} mean {s['mean']:7.3f}%  p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  "
              f"worst {s['worst']:6.2f}  (n={s['n']})", flush=True)
        return s

    def bytes_mix(frac):
        return frac * 2 * op.bytes_blk(4) + (1 - frac) * 2 * op.bytes_coord(2, nmax)

    # ---------------- controls
    print("\n== controls (all queries / odd queries) ==", flush=True)
    e = eval_mix(d, d["K"], d["V"], dense)
    add("dense f16 (exact)", e, None, 1.0, "control")
    e4 = eval_mix(d, Kq4, Vq4, dense)
    add("q4 blk32 uniform", e4, None, 1.0, "control")
    add("q4 blk32 uniform [odd]", e4, odd_tok, 1.0, "control")
    ec = eval_mix(d, Kc, Vc, dense)
    add("cold only h=0 (K q2c, V q2wht)", ec, None, 0.0, "control")
    add("cold only h=0 [odd]", ec, odd_tok, 0.0, "control")
    add("cold only h=0 [even]", ec, even_tok, 0.0, "control")
    print("  gate from oscar: q4 joint mean 8.139  p99 21.37  worst 42.99", flush=True)

    # ---------------- weights and rankings
    t0 = time.time()
    W = op.weights(d)
    w2s = (W.reshape(nt, NKV, 3, nmax) ** 2).sum(2)
    dve = np.stack([((Vc[kv] - d["V"][kv]) ** 2).sum(1) for kv in range(NKV)])
    vn2 = np.stack([(d["V"][kv] ** 2).sum(1) for kv in range(NKV)])
    print(f"\nweights + rankings {time.time()-t0:.1f}s", flush=True)

    # S0 = cold-K logits (no mask)
    t0 = time.time()
    S0 = np.empty((nt, NH, nmax))
    for kv in range(NKV):
        S0[:, 3 * kv:3 * kv + 3, :] = float(d["scale"]) * (
            d["Q"][:, 3 * kv:3 * kv + 3, :] @ Kc[kv].T)
    for h in range(NH):
        S0[:, h, :] += np.take_along_axis(d["BIAS"][:, h, :], d["IDX"], axis=1)
    print(f"cold logits {time.time()-t0:.1f}s", flush=True)

    w2c = cold_weights(d, S0)
    print(f"cold weights {time.time()-t0:.1f}s", flush=True)

    # ---------------- correctness gate
    print("\n== correctness gate: oracle path on the static h=5% mask must equal attn_pass ==", flush=True)
    k5 = max(1, int(round(0.05 * nmax)))
    meanw = W[even_tok].reshape(len(even_tok), NKV, 3, nmax).sum(2).mean(0)  # (8,nmax)
    mask5 = hot_mask_static(meanw, k5)
    K, V = static_mix(d, Kc, Vc, Kq4, Vq4, mask5)
    e_a = eval_mix(d, K, V, dense)
    e_b = eval_oracle(d, Kc, Vc, Kq4, Vq4, S0, None, dense, mask=mask5)
    print(f"  attn_pass mean {100*e_a.mean():.9f}%   oracle-path mean {100*e_b.mean():.9f}%   "
          f"max|e_a-e_b| {100*np.abs(e_a-e_b).max():.2e}", flush=True)
    assert np.abs(e_a - e_b).max() < 1e-10, "oracle path != attn_pass on the same mask"
    r_m, r_e = recall(d, W, w2s, dve, mask5, odd_tok)
    print(f"  static h=5% recall on odd queries: attention mass {r_m:.3f}  "
          f"cold-V error energy {r_e:.3f}", flush=True)

    # ---------------- static hot set (even queries only)
    print("\n== static hot set (ranked by mean attention, selected on even, metric on odd) ==",
          flush=True)
    for frac in fracs + [0.30, 0.50]:
        k = max(1, int(round(frac * nmax)))
        mask = hot_mask_static(meanw, k)
        K, V = static_mix(d, Kc, Vc, Kq4, Vq4, mask)
        e = eval_mix(d, K, V, dense)
        add(f"static h={frac*100:g}%", e, odd_tok, frac, "static",
            f"{bytes_mix(frac):.1f} B")
        if frac in (0.05, 0.10, 0.20):
            add(f"static h={frac*100:g}% [all]", e, None, frac, "static")

    print("\n== static-werr hot set (ranked by mean cold-V error energy, even -> odd) ==",
          flush=True)
    meanwerr = (w2s[even_tok] * dve[None]).mean(0)  # (8,nmax)
    for frac in fracs + [0.30, 0.50, 0.70, 0.90]:
        k = max(1, int(round(frac * nmax)))
        mask = hot_mask_static(meanwerr, k)
        K, V = static_mix(d, Kc, Vc, Kq4, Vq4, mask)
        e = eval_mix(d, K, V, dense)
        add(f"static-werr h={frac*100:g}%", e, odd_tok, frac, "static-werr",
            f"{bytes_mix(frac):.1f} B")
    rmw, rew = recall(d, W, w2s, dve, hot_mask_static(meanwerr, k5), odd_tok)
    print(f"  static-werr h=5% recall: attention mass {rmw:.3f}  "
          f"cold-V error energy {rew:.3f}", flush=True)

    print("\n== static max-coverage hot set (max over even queries, even -> odd) ==", flush=True)
    msum = W.reshape(nt, NKV, 3, nmax).sum(2)                  # (nt,8,nmax) attention mass
    maxmass = msum[even_tok].max(0)                            # (8,nmax)
    maxwerr = (w2s[even_tok] * dve[None]).max(0)               # (8,nmax)
    for name, score in (("maxmass", maxmass), ("maxwerr", maxwerr)):
        for frac in (0.05, 0.10, 0.20, 0.50):
            k = max(1, int(round(frac * nmax)))
            mask = hot_mask_static(score, k)
            K, V = static_mix(d, Kc, Vc, Kq4, Vq4, mask)
            e = eval_mix(d, K, V, dense)
            add(f"static-{name} h={frac*100:g}%", e, odd_tok, frac, f"static-{name}",
                f"{bytes_mix(frac):.1f} B")
    print("\n== static max-werr with exact f16 hot rows (selection ceiling) ==", flush=True)
    for frac in (0.05, 0.10, 0.20):
        k = max(1, int(round(frac * nmax)))
        mask = hot_mask_static(maxwerr, k)
        K, V = static_mix(d, Kc, Vc, d["K"], d["V"], mask)
        add(f"static-maxwerr f16 h={frac*100:g}%", eval_mix(d, K, V, dense), odd_tok, frac,
            "static-f16", f"{frac*512 + (1-frac)*2*op.bytes_coord(2, nmax):.1f} B")

    print("\n== recall distribution over odd (query token, KV head) pairs ==", flush=True)
    r = recall_dist(d, w2s, dve, hot_mask_static(meanwerr, k5), odd_tok)
    print(f"  static-werr h=5%   p10 {100*np.percentile(r,10):5.1f}%  p50 {100*np.percentile(r,50):5.1f}%  "
          f"mean {100*r.mean():5.1f}%  min {100*r.min():5.1f}%", flush=True)
    for frac in (0.10, 0.20, 0.50, 0.70, 0.90):
        k = max(1, int(round(frac * nmax)))
        r = recall_dist(d, w2s, dve, hot_mask_static(meanwerr, k), odd_tok)
        print(f"  static-werr h={frac*100:g}%  p10 {100*np.percentile(r,10):5.1f}%  "
              f"p50 {100*np.percentile(r,50):5.1f}%  mean {100*r.mean():5.1f}%  "
              f"min {100*r.min():5.1f}%", flush=True)
    for frac in (0.01, 0.02, 0.05, 0.10):
        rr = []
        for t in odd_tok:
            valid = int(d["VALID"][t])
            k = max(1, min(valid, int(round(frac * valid))))
            ee = w2s[t] * dve
            for kv in range(NKV):
                imp = ee[kv, :valid]
                hot = np.argpartition(-imp, k - 1)[:k]
                rr.append(float(ee[kv, hot].sum()) / max(float(ee[kv, :valid].sum()), 1e-300))
        rr = np.array(rr)
        print(f"  oracle-werr h={frac*100:g}%  p10 {100*np.percentile(rr,10):5.1f}%  "
              f"p50 {100*np.percentile(rr,50):5.1f}%  mean {100*rr.mean():5.1f}%  "
              f"min {100*rr.min():5.1f}%", flush=True)

    # ---------------- random control
    print("\n== random hot set (static shape, control) ==", flush=True)
    rng = np.random.default_rng(args.seed)
    for frac in (0.05, 0.10):
        k = max(1, int(round(frac * nmax)))
        m = np.zeros((NKV, nmax), dtype=bool)
        for kv in range(NKV):
            m[kv, rng.choice(nmax, k, replace=False)] = True
        K, V = static_mix(d, Kc, Vc, Kq4, Vq4, m)
        add(f"random h={frac*100:g}%", eval_mix(d, K, V, dense), odd_tok, frac, "random")

    # ---------------- oracle hot sets
    print("\n== oracle hot set (per query/KV head, dense weights) ==", flush=True)
    for rank, imp in (("werr", w2s * dve[None]), ("wv", w2s * vn2[None])):
        for frac in ([0.01] + fracs):
            t0 = time.time()
            e = eval_oracle(d, Kc, Vc, Kq4, Vq4, S0, imp, dense, frac=frac)
            add(f"oracle-{rank} h={frac*100:g}%", e, odd_tok, frac, "oracle")
            print(f"       [{time.time()-t0:.1f}s]", flush=True)

    print("\n== oracle-wv ranked by COLD-pass weights (two-pass deployable ranking) ==", flush=True)
    impc = w2c * vn2[None]
    for frac in (0.02, 0.05, 0.10):
        e = eval_oracle(d, Kc, Vc, Kq4, Vq4, S0, impc, dense, frac=frac)
        add(f"oracle-wv-cold h={frac*100:g}%", e, odd_tok, frac, "oracle-cold")

    # ---------------- exact f16 hot, oracle-wv
    print("\n== oracle-wv, hot rows exact f16 (ceiling) ==", flush=True)
    impv = w2s * vn2[None]
    for frac in (0.01, 0.02, 0.05, 0.10, 0.20):
        e = eval_oracle(d, Kc, Vc, d["K"], d["V"], S0, impv, dense, frac=frac)
        add(f"oracle-wv f16 h={frac*100:g}%", e, odd_tok, frac, "oracle-f16",
            f"{frac*2*256.0 + (1-frac)*2*op.bytes_coord(2, nmax):.1f} B")

    # ---------------- side diagnosis: only K or only V hot
    print("\n== side diagnosis, static hot, h=5/10% ==", flush=True)
    for frac in (0.05, 0.10):
        k = max(1, int(round(frac * nmax)))
        mask = hot_mask_static(meanw, k)
        K = np.where(mask[:, :, None], Kq4, Kc)
        add(f"static h={frac*100:g}% K-hot only", eval_mix(d, K, Vc, dense), odd_tok, frac, "static-k")
        V = np.where(mask[:, :, None], Vq4, Vc)
        add(f"static h={frac*100:g}% V-hot only", eval_mix(d, Kc, V, dense), odd_tok, frac, "static-v")

    # ---------------- csv
    csv = os.path.join(args.out, "hotcold.csv")
    with open(csv, "w") as fh:
        fh.write("tag,mode,frac,mean,p90,p99,worst,n,cold_bytes,hot_bytes,note\n")
        for r in rows:
            fh.write("{},{},{:.4f},{:.5f},{:.5f},{:.5f},{:.5f},{},{:.3f},{:.3f},{}\n".format(
                r["tag"], r["mode"], r["frac"], r["mean"], r["p90"], r["p99"],
                r["worst"], r["n"], r["cold"], r["hot"], r["note"]))
    print(f"\nwrote {csv}   total {time.time()-t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
