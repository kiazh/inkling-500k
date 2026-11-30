#!/usr/bin/env python3
"""CISA CPU pre-screen on the real 128K dump.

Compares, on the same held-out queries and the same exact union:

  cisa      16-token chunk means, one index query per KV group calibrated by
            KL to the group-average attention, top chunks + 1,028-key recent
  squeezed  k-means centroids of K, key-level centroid scoring, same union
  pq88w     the current Sigma_q-whitened 8-bit PQ score, same union
  exact     oracle top-k by the true score, same union (upper bound)

All arms use the same one-global-tail term (lambda=1.4) for the unselected
mass, so the comparison is selection quality, not tail handling.

The dense reference is exact softmax over the q4_0 K/V of the dump, with the
dump's own bias table and per-query valid prefix. No GPU, no engine binary.

Usage:
  python scripts/cisa-prescreen.py \
    --dump results/raw/sparse-128k-final/dump \
    --out results/raw/cisa-prescreen

The dump layout (from rust-engine/src/bin/attn-refine.rs):
  q.bin     128 x 24 x 128 f32
  k/v.bin   n_keys x 8 KV heads x 72 B q4_0 (4 blocks of 32)
  bias.bin  128 x 24 x 1025 f32
  index.bin 128 x n_keys i32 (distance bucket)
  mask.bin  128 x n_keys f16 (finite = valid prefix)
  meta.txt  kq_scale=...
"""
import argparse
import json
import os
import struct
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NKV, NH, HD = 8, 24, 128
CHUNK = 16
RECENT = 1028
LAM = 1.4
SCALE = 1.0 / np.sqrt(HD)
NSPLIT, KSUB, SDIM = 8, 256, 16
EPS = 1e-12


def load_dump(d):
    meta = open(os.path.join(d, "meta.txt"), encoding="utf-8").read()
    scale = None
    for tok in meta.split():
        if tok.startswith("kq_scale="):
            scale = float(tok.split("=", 1)[1])
    if scale is None:
        raise SystemExit("meta.txt has no kq_scale")
    q = np.fromfile(os.path.join(d, "q.bin"), dtype="<f4").reshape(-1, NH, HD)
    bias = np.fromfile(os.path.join(d, "bias.bin"), dtype="<f4").reshape(-1, NH, 1025)
    nq = q.shape[0]
    idx = np.fromfile(os.path.join(d, "index.bin"), dtype="<i4").reshape(nq, -1)
    mask = np.fromfile(os.path.join(d, "mask.bin"), dtype="<f2").reshape(nq, -1)
    valid = np.isfinite(mask).sum(1).astype(np.int64)
    if idx.shape != mask.shape:
        raise SystemExit(f"index/mask shape mismatch {idx.shape} {mask.shape}")
    return dict(dir=d, q=q, bias=bias, idx=idx, mask=mask, valid=valid,
                scale=np.float32(scale), n_keys=idx.shape[1], nq=nq)


def deq_q4_72(rows):
    """(n, 72) llama.cpp q4_0 -> (n, 128) f32."""
    n = rows.shape[0]
    out = np.empty((n, HD), np.float32)
    for b in range(4):
        o = b * 18
        sc = np.ascontiguousarray(rows[:, o:o + 2]).view("<f2").astype(np.float32).reshape(n)
        by = rows[:, o + 2:o + 18]
        lo = (by & 15).astype(np.float32) - 8.0
        hi = (by >> 4).astype(np.float32) - 8.0
        out[:, b * 32:b * 32 + 16] = lo * sc[:, None]
        out[:, b * 32 + 16:b * 32 + 32] = hi * sc[:, None]
    return out


class KV:
    def __init__(self, dump_dir, n_keys):
        self.k = np.memmap(os.path.join(dump_dir, "k.bin"), dtype=np.uint8, mode="r")
        self.v = np.memmap(os.path.join(dump_dir, "v.bin"), dtype=np.uint8, mode="r")
        self.n_keys = n_keys
        self.row = 72
        self.nkv = NKV
        assert len(self.k) == n_keys * NKV * self.row, (len(self.k), n_keys)

    def head(self, which, kv):
        b = self.k if which == "k" else self.v
        raw = np.asarray(b).reshape(self.n_keys, NKV, self.row)[:, kv, :]
        return deq_q4_72(raw)


def clip_eig(S):
    w, V = np.linalg.eigh(S.astype(np.float64))
    w = np.maximum(w, 1e-4 * max(float(w[-1]), 1e-30))
    wq = (V * (1.0 / np.sqrt(w))) @ V.T
    wk = (V * np.sqrt(w)) @ V.T
    return wq.astype(np.float32), wk.astype(np.float32)


def train_pq(pts, iters=6):
    """Deterministic Lloyd per 16-dim split, same init as the engine."""
    n = len(pts)
    out = np.empty((NSPLIT, KSUB, SDIM), np.float32)
    for s in range(NSPLIT):
        x = pts[:, s * SDIM:(s + 1) * SDIM]
        cb = np.array([x[(c * 7919 + 13) % n] for c in range(KSUB)], np.float32)
        for _ in range(iters):
            d2 = (x * x).sum(1)[:, None] - 2.0 * (x @ cb.T) + (cb * cb).sum(1)[None, :]
            a = d2.argmin(1)
            for c in range(KSUB):
                m = a == c
                if m.any():
                    cb[c] = x[m].mean(0)
        out[s] = cb
    return out


def encode_pq(pts, cent):
    n = len(pts)
    codes = np.empty((n, NSPLIT), np.uint8)
    step = 16384
    for i in range(0, n, step):
        j = min(n, i + step)
        x = pts[i:j]
        for s in range(NSPLIT):
            xs = x[:, s * SDIM:(s + 1) * SDIM]
            cb = cent[s]
            d2 = (xs * xs).sum(1)[:, None] - 2.0 * (xs @ cb.T) + (cb * cb).sum(1)[None, :]
            codes[i:j, s] = d2.argmin(1)
    return codes


def fit_pq(K, q_even, kv):
    Q = q_even[:, kv * 3:(kv + 1) * 3, :].reshape(-1, HD).astype(np.float64)
    S = (Q.T @ Q) / max(len(Q), 1)
    wq, wk = clip_eig(S)

    n = len(K)
    keys = 3072
    per = 768
    wins = max(1, keys // per)
    if n <= keys:
        sample = K.copy()
    else:
        offs = [int(round(i * (n - per) / max(wins - 1, 1))) for i in range(wins)]
        sample = np.concatenate([K[o:o + per] for o in offs], axis=0)[:keys]
    mu_k = sample.mean(0).astype(np.float32)
    mu_w = (wk @ mu_k.astype(np.float64)).astype(np.float32)
    pts = ((sample.astype(np.float64) - mu_k) @ wk.T).astype(np.float32)
    cent = train_pq(pts)
    allpts = ((K.astype(np.float64) - mu_k) @ wk.T).astype(np.float32)
    codes = encode_pq(allpts, cent)
    return dict(wq=wq, wk=wk, mu_w=mu_w, cent=cent, codes=codes, mu_k=mu_k)


def pq_scores(q3, pq, bias_t, idx_t, heads):
    wq_q = (q3.astype(np.float64) @ pq["wq"].T).astype(np.float32)  # (3,128)
    lut = np.empty((3, NSPLIT, KSUB), np.float32)
    for s in range(NSPLIT):
        lut[:, s, :] = (wq_q[:, s * SDIM:(s + 1) * SDIM] @ pq["cent"][s].T) * SCALE
    mdot = (wq_q @ pq["mu_w"]) * SCALE  # (3,)
    n = len(idx_t)
    scores = np.empty((3, n), np.float32)
    for h in range(3):
        scores[h] = mdot[h] + bias_t[heads[h]][idx_t]
    codes = pq["codes"][:n]
    for s in range(NSPLIT):
        scores += lut[:, s, :][:, codes[:, s]]
    return scores


def exact_scores(K, q3, bias_t, idx_t, heads):
    n = len(idx_t)
    s = (K[:n].astype(np.float64) @ q3.T.astype(np.float64)).astype(np.float32) * SCALE
    s += bias_t[heads][:, idx_t].T
    return s


def softmax_rows(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), EPS)


def cisa_chunk_means(K):
    nch = len(K) // CHUNK
    return K[:nch * CHUNK].reshape(nch, CHUNK, HD).mean(1)


def cisa_bias_chunk(bias_t, idx_t, heads, ne):
    b = bias_t[heads][:, idx_t[:ne * CHUNK]]  # (3, ne*CHUNK)
    return b.reshape(3, ne, CHUNK).mean(2).mean(0)  # (ne,)


def cisa_calibrate(K, chunk_means, q, bias, idx, valid, even, kv, scale):
    heads = np.arange(kv * 3, kv * 3 + 3)
    kl = np.zeros(4, np.float64)
    for t in even:
        n = int(valid[t])
        ne = (n - RECENT) // CHUNK
        if ne < 2:
            continue
        q3 = q[t, kv * 3:(kv + 1) * 3].astype(np.float32)
        idx_t = idx[t, :n]
        bias_t = bias[t]
        s = exact_scores(K, q3, bias_t, idx_t, heads)
        m = s.max(0)
        w = np.exp(s - m)
        pstar = w[:ne * CHUNK].reshape(ne, CHUNK, 3).sum(1).mean(1).astype(np.float64)
        pstar /= max(pstar.sum(), EPS)
        cb = cisa_bias_chunk(bias_t, idx_t, heads, ne).astype(np.float64)
        cands = [q3[0], q3[1], q3[2], q3.mean(0)]
        for ci, qc in enumerate(cands):
            cs = (chunk_means[:ne].astype(np.float64) @ qc.astype(np.float64)) * scale + cb
            p = softmax_rows(cs[None, :])[0]
            kl[ci] += float(np.sum(pstar * np.log((pstar + EPS) / (p + EPS))))
    return int(np.argmin(kl)), kl


def topk_idx(x, k):
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= len(x):
        return np.arange(len(x), dtype=np.int64)
    return np.argpartition(-x, k - 1)[:k].astype(np.int64)


def union_cisa(chunk_scores, n, target, ne):
    recent = min(RECENT, n)
    k = int(np.floor((target * n - recent) / CHUNK))
    k = max(0, min(k, ne))
    sel = np.zeros(n, bool)
    sel[n - recent:] = True
    top = topk_idx(chunk_scores[:ne], k)
    for c in top:
        sel[int(c) * CHUNK:(int(c) + 1) * CHUNK] = True
    return np.flatnonzero(sel)


def union_squeezed(cent_scores, cid, n, target):
    recent = min(RECENT, n)
    k = int(round(target * n)) - recent
    k = max(0, min(k, n - recent))
    key_score = cent_scores[cid[:n]].max(1)
    top = topk_idx(key_score[:n - recent], k)
    sel = np.zeros(n, bool)
    sel[n - recent:] = True
    sel[top] = True
    return np.flatnonzero(sel)


def union_pq(scores, n, target):
    recent = min(RECENT, n)
    target_n = int(round(target * n))
    k = max(0, min(target_n - recent, n - recent))
    k0 = int(np.ceil(0.45 * target_n)) if target_n else 0
    k0 = max(0, min(k0, n - recent))
    sel = np.zeros(n, bool)
    sel[n - recent:] = True
    for h in range(3):
        top = topk_idx(scores[h, :n - recent], k0)
        sel[top] = True
    cnt = int(sel.sum())
    if cnt > target_n:
        cand = np.flatnonzero(sel & (np.arange(n) < n - recent))
        order = cand[np.argsort(np.max(scores[:, cand], axis=0))]
        sel[order[:cnt - target_n]] = False
    elif cnt < target_n:
        cand = np.flatnonzero(~sel & (np.arange(n) < n - recent))
        order = cand[np.argsort(-np.max(scores[:, cand], axis=0))]
        sel[order[:target_n - cnt]] = True
    return np.flatnonzero(sel)


def union_exact_topk(scores, n, target):
    recent = min(RECENT, n)
    k = int(round(target * n)) - recent
    k = max(0, min(k, n - recent))
    key_score = scores.max(1)
    top = topk_idx(key_score[:n - recent], k)
    sel = np.zeros(n, bool)
    sel[n - recent:] = True
    sel[top] = True
    return np.flatnonzero(sel)


def union_oracle_chunk(w, n, target, ne):
    """Best possible 16-token chunk selection: top chunks by true group mass."""
    recent = min(RECENT, n)
    k = int(np.floor((target * n - recent) / CHUNK))
    k = max(0, min(k, ne))
    mass = w[:ne * CHUNK].reshape(ne, CHUNK, 3).sum(1).mean(1)
    top = topk_idx(mass, k)
    sel = np.zeros(n, bool)
    sel[n - recent:] = True
    for c in top:
        sel[int(c) * CHUNK:(int(c) + 1) * CHUNK] = True
    return np.flatnonzero(sel)


def approx_head(w, V, K, q3, bias_t, idx_t, heads, U, n, m, tot, dense, dm):
    wu = w[U]
    st = wu.sum(0).astype(np.float64)
    o = (V[U].T.astype(np.float64) @ wu.astype(np.float64))
    tail_true = tot - st
    if len(U) < n:
        r = n - len(U)
        ksum = K[:n].sum(0).astype(np.float64)
        vsum = V[:n].sum(0).astype(np.float64)
        bsum = bias_t[heads][:, idx_t].sum(1).astype(np.float64)
        kres = (ksum - K[U].sum(0)) / r
        bres = bias_t[heads][:, idx_t].mean(1)
        e = np.exp((q3.astype(np.float64) @ kres) * SCALE + bres - m) * LAM
        o += (vsum - V[U].sum(0))[:, None] * e[None, :]
        st += e * r
    out = o / np.maximum(st, EPS)
    err_num = float(((out - dense) ** 2).sum())
    den = float((dense ** 2).sum())
    dot = float((out * dense).sum())
    na = float((out ** 2).sum())
    if len(U) >= 2:
        top2 = np.partition(wu, -2, axis=0)[-2:, :]
        am = (top2[-1] - top2[-2]) / np.maximum(tot, EPS)
    else:
        am = np.zeros(3, np.float64)
    return dict(err_num=err_num, den=den, dot=dot, na=na,
                am=am, dm=dm, ptail=tail_true / np.maximum(tot, EPS),
                union=len(U) / n)


def acc_add(acc, key, t_idx, r):
    a = acc.setdefault(key, {
        "err_num": np.zeros(128), "den": np.zeros(128), "dot": np.zeros(128),
        "na": np.zeros(128), "am": np.zeros(128), "dm": np.zeros(128),
        "ptail": np.zeros(128), "union": np.zeros(128), "n": np.zeros(128, int),
    })
    a["err_num"][t_idx] += r["err_num"]
    a["den"][t_idx] += r["den"]
    a["dot"][t_idx] += r["dot"]
    a["na"][t_idx] += r["na"]
    a["am"][t_idx] += float(np.sum(r["am"]))
    a["dm"][t_idx] += float(np.sum(r["dm"]))
    a["ptail"][t_idx] += float(np.mean(r["ptail"]))
    a["union"][t_idx] += float(r["union"])
    a["n"][t_idx] += 1


def finalize(acc, name):
    rows = []
    for key, a in sorted(acc.items()):
        nz = a["n"] > 0
        err = np.sqrt(a["err_num"][nz] / np.maximum(a["den"][nz], EPS))
        cos = a["dot"][nz] / np.sqrt(np.maximum(a["na"][nz] * a["den"][nz], EPS))
        mr = a["am"][nz] / np.maximum(a["dm"][nz], EPS)
        rows.append(dict(
            method=key[0], target=key[1], n=int(nz.sum()),
            mean_err=float(err.mean()), worst_err=float(err.max()),
            p50_err=float(np.percentile(err, 50)), p90_err=float(np.percentile(err, 90)),
            mean_cos=float(cos.mean()), mean_margin_ratio=float(mr.mean()),
            mean_margin_loss=float(np.mean(1.0 - mr)),
            mean_p_tail=float((a["ptail"][nz] / a["n"][nz]).mean()),
            mean_union=float((a["union"][nz] / a["n"][nz]).mean()),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.path.join(ROOT, "results", "raw", "sparse-128k-final", "dump"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "raw", "cisa-prescreen"))
    ap.add_argument("--heads", type=int, default=NKV, help="debug: first N KV heads")
    ap.add_argument("--eval-every", type=int, default=2, help="1=all queries, 2=odd held-out")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    d = load_dump(args.dump)
    kvsrc = KV(args.dump, d["n_keys"])
    q, bias, idx, valid, scale = d["q"], d["bias"], d["idx"], d["valid"], d["scale"]
    even = np.arange(0, d["nq"], 2)
    odd = np.arange(1, d["nq"], args.eval_every) if args.eval_every > 1 else np.arange(d["nq"])
    targets = [0.125, 0.0625]
    methods = ["cisa", "squeezed", "pq88w", "oracle_chunk", "exact_topk"]
    acc = {}
    per_query = []
    t0 = time.time()

    for kv in range(min(args.heads, NKV)):
        K = kvsrc.head("k", kv)
        V = kvsrc.head("v", kv)
        chunk_means = cisa_chunk_means(K)
        chosen, kl = cisa_calibrate(K, chunk_means, q, bias, idx, valid, even, kv, float(scale))
        # Squeezed: k-means on a uniform sample, assign all keys.
        n = len(K)
        ns = min(8192, n)
        samp = K[np.linspace(0, n - 1, ns).astype(np.int64)]
        Kc = 2048
        C = samp[np.linspace(0, ns - 1, Kc).astype(np.int64)].copy()
        for _ in range(6):
            d2 = (samp * samp).sum(1)[:, None] - 2.0 * (samp @ C.T) + (C * C).sum(1)[None, :]
            a = d2.argmin(1)
            for c in range(Kc):
                m = a == c
                if m.any():
                    C[c] = samp[m].mean(0)
        cid = np.empty(n, np.int32)
        step = 16384
        for i in range(0, n, step):
            j = min(n, i + step)
            x = K[i:j]
            d2 = (x * x).sum(1)[:, None] - 2.0 * (x @ C.T) + (C * C).sum(1)[None, :]
            cid[i:j] = d2.argmin(1)
        pq = fit_pq(K, q, kv)
        q_even = q[even, kv * 3:(kv + 1) * 3]
        print(f"kv{kv}: cisa candidate {chosen} kl {np.round(kl, 3).tolist()} "
              f"kmeans {Kc} pq {pq['cent'].shape} [{time.time()-t0:.1f}s]", flush=True)

        for ti, t in enumerate(odd):
            n = int(valid[t])
            q3 = q[t, kv * 3:(kv + 1) * 3].astype(np.float32)
            idx_t = idx[t, :n]
            bias_t = bias[t]
            heads = np.arange(kv * 3, kv * 3 + 3)
            s = exact_scores(K, q3, bias_t, idx_t, heads)
            m = s.max(0)
            w = np.exp(s - m)
            tot = w.sum(0).astype(np.float64)
            dense = (V[:n].T.astype(np.float64) @ w.astype(np.float64)) / np.maximum(tot, EPS)
            top2 = np.partition(w, -2, axis=0)[-2:, :]
            dm = (top2[-1] - top2[-2]) / np.maximum(tot, EPS)

            ne = (n - RECENT) // CHUNK
            qc = q3[chosen] if chosen < 3 else q3.mean(0)
            cb = cisa_bias_chunk(bias_t, idx_t, heads, ne)
            cs = (chunk_means[:ne].astype(np.float64) @ qc.astype(np.float64)) * float(scale) + cb
            cent_scores = (C.astype(np.float64) @ q3.T.astype(np.float64)) * float(scale)
            pqs = pq_scores(q3, pq, bias_t, idx_t, heads)

            for target in targets:
                U = union_cisa(cs, n, target, ne)
                r = approx_head(w, V, K, q3, bias_t, idx_t, heads, U, n, m, tot, dense, dm)
                acc_add(acc, ("cisa", target), ti, r)
                per_query.append(dict(method="cisa", target=target, t=int(t), n=n,
                                      **{k: (float(v) if np.ndim(v) == 0 else None) for k, v in r.items()}))

                U = union_oracle_chunk(w, n, target, ne)
                r = approx_head(w, V, K, q3, bias_t, idx_t, heads, U, n, m, tot, dense, dm)
                acc_add(acc, ("oracle_chunk", target), ti, r)

                U = union_squeezed(cent_scores, cid, n, target)
                r = approx_head(w, V, K, q3, bias_t, idx_t, heads, U, n, m, tot, dense, dm)
                acc_add(acc, ("squeezed", target), ti, r)

                U = union_pq(pqs, n, target)
                r = approx_head(w, V, K, q3, bias_t, idx_t, heads, U, n, m, tot, dense, dm)
                acc_add(acc, ("pq88w", target), ti, r)

                U = union_exact_topk(s, n, target)
                r = approx_head(w, V, K, q3, bias_t, idx_t, heads, U, n, m, tot, dense, dm)
                acc_add(acc, ("exact_topk", target), ti, r)

    rows = finalize(acc, args.out)
    csv = os.path.join(args.out, "cisa-prescreen.csv")
    with open(csv, "w", encoding="utf-8") as f:
        f.write("method,target,n,mean_err,worst_err,p50_err,p90_err,mean_cos,"
                "mean_margin_ratio,mean_margin_loss,mean_p_tail,mean_union\n")
        for r in rows:
            f.write(f"{r['method']},{r['target']},{r['n']},{r['mean_err']:.6f},"
                    f"{r['worst_err']:.6f},{r['p50_err']:.6f},{r['p90_err']:.6f},"
                    f"{r['mean_cos']:.8f},{r['mean_margin_ratio']:.6f},"
                    f"{r['mean_margin_loss']:.6f},{r['mean_p_tail']:.6f},"
                    f"{r['mean_union']:.6f}\n")
    meta = dict(dump=args.dump, heads=args.heads, eval_queries=len(odd),
                fit_queries=len(even), targets=targets, recent=RECENT, lam=LAM,
                chunk=CHUNK, scale=float(scale), elapsed_s=time.time() - t0)
    json.dump(dict(meta=meta, rows=rows), open(os.path.join(args.out, "cisa-prescreen.json"), "w"), indent=1)

    print(f"\n{'method':10s} {'target':>7s} {'n':>3s} {'mean':>8s} {'worst':>8s} {'cos':>9s} {'mrg':>7s} {'ptail':>7s} {'union':>7s}")
    for r in rows:
        print(f"{r['method']:10s} {r['target']:7.4f} {r['n']:3d} "
              f"{100*r['mean_err']:8.3f} {100*r['worst_err']:8.3f} "
              f"{r['mean_cos']:9.6f} {r['mean_margin_ratio']:7.3f} "
              f"{r['mean_p_tail']:7.3f} {100*r['mean_union']:7.2f}%")
    print(f"\nwrote {csv}\nand {os.path.join(args.out, 'cisa-prescreen.json')}")


if __name__ == "__main__":
    main()
