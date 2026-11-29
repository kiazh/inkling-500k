#!/usr/bin/env python3
"""Fit per-head linear K/V maps between two full-attention layers of the 128K dump.

The dumped tensors are q4_0 KV cache views, layout [head_dim, n_head_kv, n_kv],
so cell j of head h is 4 q4_0 blocks starting at j*nb2 + h*nb1.

We fit, per KV head,
    k_tgt ~ k_src @ M + b        (row form, 128x128 M)
    v_tgt ~ v_src @ N + d
and truncate M and N to rank r. At inference the K map is folded into Q
(q' = M q, exact: q.M^T.k = (M q).k) and the V map is applied to the attention
output (sum p (N^T v + d) = N^T out + d), so no extra KV traffic is needed.

Writes a binary correction file. See kv_synth_write() for the ggml layout.
"""
import argparse
import json
import os
import struct

import numpy as np

QK = 32
BLOCK = 18  # q4_0: fp16 d + 16 bytes of nibbles

def dequant_q4_0(raw, n_kv, n_head, head_dim, nb1, nb2):
    """Return float32 [n_kv, n_head, head_dim]."""
    assert head_dim % QK == 0
    nblk = head_dim // QK
    out = np.empty((n_kv, n_head, head_dim), dtype=np.float32)
    for h in range(n_head):
        for b in range(nblk):
            off = h * nb1 + b * BLOCK
            blk = np.frombuffer(raw, dtype=np.uint8, count=BLOCK * n_kv, offset=off)
            # stride between keys is nb2
            blk = np.lib.stride_tricks.as_strided(
                blk, shape=(n_kv, BLOCK), strides=(nb2, 1), writeable=False)
            d = blk[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_kv)
            qs = blk[:, 2:18].astype(np.int16)
            lo = (qs & 0x0F) - 8
            hi = (qs >> 4) - 8
            vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d[:, None]
            out[:, h, b * QK:(b + 1) * QK] = vals
    return out

def load_kv(path, n_kv, n_head, head_dim, nb1, nb2):
    raw = np.fromfile(path, dtype=np.uint8)
    return dequant_q4_0(raw, n_kv, n_head, head_dim, nb1, nb2)

def fit_map(X, Y, rank):
    """row map: Y ~ X @ M + b, rank-r M. Returns M, b and diagnostics."""
    Xm = X.mean(axis=0, keepdims=True)
    Ym = Y.mean(axis=0, keepdims=True)
    Xc = X - Xm
    Yc = Y - Ym
    # M = (Xc^T Xc)^-1 Xc^T Yc, solved with lstsq
    M, _, _, _ = np.linalg.lstsq(Xc, Yc, rcond=None)
    b = (Ym - Xm @ M).reshape(-1)
    if rank > 0:
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        M = (U[:, :rank] * S[:rank]) @ Vt[:rank, :]
        b = (Ym - Xm @ M).reshape(-1)
    resid = Yc - Xc @ M
    rel = np.linalg.norm(resid) / max(np.linalg.norm(Yc), 1e-12)
    rel_id = np.linalg.norm(Yc - Xc) / max(np.linalg.norm(Yc), 1e-12)
    sv = np.linalg.svd(M, compute_uv=False)
    return M, b, float(rel), float(rel_id), float(sv[0]), float(sv[min(rank, len(sv)) - 1] if rank > 0 else sv[-1])

def write_corr(path, entries):
    """entries: list of (target_layer, n_head, head_dim, [ (M, b, N, d), ... ])"""
    with open(path, 'wb') as f:
        f.write(b'KVCR')
        f.write(struct.pack('<ii', 1, len(entries)))
        for tgt, n_head, hd, heads in entries:
            f.write(struct.pack('<iii', tgt, n_head, hd))
            for (M, b, N, d) in heads:
                # ggml tensor ne=[hd, hd]: W[t,j] at t + hd*j, mul_mat(W,x) = W^T x
                # K: want q' = M q  ->  W[t,j] = M[j,t]
                f.write(np.asarray(M.T, dtype=np.float32).flatten(order='F').tobytes())
                f.write(np.asarray(b, dtype=np.float32).tobytes())
                # V: want out' = N^T out  ->  W[t,j] = N[t,j]
                f.write(np.asarray(N, dtype=np.float32).flatten(order='F').tobytes())
                f.write(np.asarray(d, dtype=np.float32).tobytes())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', required=True)
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--src', type=int, required=True)
    ap.add_argument('--targets', type=int, nargs='+', required=True)
    ap.add_argument('--ranks', type=int, nargs='+', default=[4, 8])
    ap.add_argument('--n-kv', type=int, default=32512)
    ap.add_argument('--n-head', type=int, default=8)
    ap.add_argument('--head-dim', type=int, default=128)
    ap.add_argument('--nb1', type=int, default=72)
    ap.add_argument('--nb2', type=int, default=576)
    args = ap.parse_args()

    report = {'dump': args.dump, 'src': args.src, 'targets': args.targets,
              'n_kv': args.n_kv, 'n_head': args.n_head, 'head_dim': args.head_dim,
              'ranks': {}, 'pairs': {}}

    K_src = load_kv(os.path.join(args.dump, f'l{args.src}_k.bin'),
                    args.n_kv, args.n_head, args.head_dim, args.nb1, args.nb2)
    V_src = load_kv(os.path.join(args.dump, f'l{args.src}_v.bin'),
                    args.n_kv, args.n_head, args.head_dim, args.nb1, args.nb2)

    fits = {}
    for tgt in args.targets:
        K_tgt = load_kv(os.path.join(args.dump, f'l{tgt}_k.bin'),
                        args.n_kv, args.n_head, args.head_dim, args.nb1, args.nb2)
        V_tgt = load_kv(os.path.join(args.dump, f'l{tgt}_v.bin'),
                        args.n_kv, args.n_head, args.head_dim, args.nb1, args.nb2)
        pair = {}
        for h in range(args.n_head):
            X = K_src[:, h, :]
            Y = K_tgt[:, h, :]
            M, b, rel, rel_id, smax, _ = fit_map(X, Y, 0)
            # full-rank cosine of the two means, for context
            vx = V_src[:, h, :]
            vy = V_tgt[:, h, :]
            N, d, vrel, vrel_id, _, _ = fit_map(vx, vy, 0)
            pair[h] = {
                'k_relerr_full': rel, 'k_relerr_identity': rel_id,
                'v_relerr_full': vrel, 'v_relerr_identity': vrel_id,
                'k_cos_src_tgt': float(np.sum(X * Y) / (np.linalg.norm(X) * np.linalg.norm(Y))),
                'k_mean_cos': float(np.sum(X.mean(0) * Y.mean(0)) /
                                    (np.linalg.norm(X.mean(0)) * np.linalg.norm(Y.mean(0)))),
                'k_sv_max': smax,
            }
            for r in args.ranks:
                Mr, br, relr, _, _, svr = fit_map(X, Y, r)
                vr, dr, vrelr, _, _, _ = fit_map(vx, vy, r)
                pair[h].setdefault('rank', {})[str(r)] = {
                    'k_relerr': relr, 'v_relerr': vrelr, 'rank_sv': svr,
                }
                fits.setdefault((tgt, r), {})[h] = (Mr, br, vr, dr)
        report['pairs'][str(tgt)] = pair

    for r in args.ranks:
        entries = []
        for tgt in args.targets:
            pts = []
            for h in range(args.n_head):
                Mr, br, vr, dr = fits[(tgt, r)][h]
                pts.append((Mr, br, vr, dr))
            entries.append((tgt, args.n_head, args.head_dim, pts))
        path = f'{args.out_prefix}-r{r}.bin'
        write_corr(path, entries)
        report['ranks'][str(r)] = {'file': path, 'bytes': os.path.getsize(path)}

    with open(f'{args.out_prefix}.json', 'w') as f:
        json.dump(report, f, indent=1, sort_keys=True)

    print(f"src={args.src} targets={args.targets} n_kv={args.n_kv}")
    for tgt_s, pair in report['pairs'].items():
        for r in args.ranks:
            k = np.mean([pair[h]['rank'][str(r)]['k_relerr'] for h in range(args.n_head)])
            v = np.mean([pair[h]['rank'][str(r)]['v_relerr'] for h in range(args.n_head)])
            kw = max(pair[h]['rank'][str(r)]['k_relerr'] for h in range(args.n_head))
            print(f"  {args.src}->{tgt_s} r={r}: K relerr mean {k:.4f} worst {kw:.4f}, V relerr mean {v:.4f}")
        kf = np.mean([pair[h]['k_relerr_full'] for h in range(args.n_head)])
        vf = np.mean([pair[h]['v_relerr_full'] for h in range(args.n_head)])
        ki = np.mean([pair[h]['k_relerr_identity'] for h in range(args.n_head)])
        vi = np.mean([pair[h]['v_relerr_identity'] for h in range(args.n_head)])
        kc = np.mean([pair[h]['k_cos_src_tgt'] for h in range(args.n_head)])
        print(f"  {args.src}->{tgt_s} full rank: K {kf:.4f} V {vf:.4f}; identity K {ki:.4f} V {vi:.4f}; K cos {kc:.4f}")

if __name__ == '__main__':
    main()
