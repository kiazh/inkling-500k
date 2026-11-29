#!/usr/bin/env python3
"""Diagnostics for cross-layer K/V synthesis: rank curve, diagonals, rope blocks."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from kv_synth_fit import load_kv, fit_map

D = 'results/raw/kv4-dump-32k/dump'
N, H, HD, NB1, NB2 = 32512, 8, 128, 72, 576
rng = np.random.default_rng(0)

def stats(tag, X, Y):
    print(f'{tag}: |X|={np.linalg.norm(X)/np.sqrt(len(X)):.3f} |Y|={np.linalg.norm(Y)/np.sqrt(len(Y)):.3f} '
          f'mean|X|={np.linalg.norm(X.mean(0)):.3f} mean|Y|={np.linalg.norm(Y.mean(0)):.3f}')

def rope_block_fit(X, Y):
    """LS with M restricted to 2x2 blocks per RoPE pair (a_i I + b_i J)."""
    n = X.shape[1] // 2
    cols = []
    for i in range(n):
        e = np.zeros(X.shape[1]); e[2*i] = 1; e[2*i+1] = 1
        cols.append(e)
    # build design: for each pair, two features per output... solve per output dim is
    # easier: Y[:, 2i], Y[:, 2i+1] from X[:, 2i], X[:, 2i+1] with a shared 2x2 block.
    Yc = Y - Y.mean(0)
    Xc = X - X.mean(0)
    M = np.zeros((X.shape[1], X.shape[1]))
    # per output pair solve jointly: [y0 y1] = [x0 x1] @ B^T with B = [[a,-b],[b,a]]? use full 2x2
    for i in range(n):
        Xi = Xc[:, 2*i:2*i+2]
        Yi = Yc[:, 2*i:2*i+2]
        B, _, _, _ = np.linalg.lstsq(Xi, Yi, rcond=None)  # 2x2
        M[2*i:2*i+2, 2*i:2*i+2] = B
    rel = np.linalg.norm(Yc - Xc @ M) / np.linalg.norm(Yc)
    return rel

for tgt in (17,):
    Ks = load_kv(os.path.join(D, 'l11_k.bin'), N, H, HD, NB1, NB2)
    Kt = load_kv(os.path.join(D, f'l{tgt}_k.bin'), N, H, HD, NB1, NB2)
    Vs = load_kv(os.path.join(D, 'l11_v.bin'), N, H, HD, NB1, NB2)
    Vt = load_kv(os.path.join(D, f'l{tgt}_v.bin'), N, H, HD, NB1, NB2)
    for h in range(H):
        X, Y = Ks[:, h, :], Kt[:, h, :]
        if h == 0:
            stats(f'K h{h}', X, Y)
            stats(f'V h{h}', Vs[:, h, :], Vt[:, h, :])
        Xc, Yc = X - X.mean(0), Y - Y.mean(0)
        row = []
        for r in (1, 2, 4, 8, 16, 32, 64, 128):
            M, b, rel, _, _, _ = fit_map(X, Y, r)
            row.append(f'{r}:{rel:.3f}')
        # diagonal map
        dg = (Xc * Yc).sum(0) / ((Xc * Xc).sum(0) + 1e-9)
        rel_d = np.linalg.norm(Yc - Xc * dg) / np.linalg.norm(Yc)
        rel_rb = rope_block_fit(X, Y)
        # V rank curve
        Xv, Yv = Vs[:, h, :], Vt[:, h, :]
        vrow = []
        for r in (1, 4, 8, 32, 128):
            M, b, rel, _, _, _ = fit_map(Xv, Yv, r)
            vrow.append(f'{r}:{rel:.3f}')
        print(f'h{h} K ' + ' '.join(row) + f' diag {rel_d:.3f} rope2x2 {rel_rb:.3f}')
        print(f'h{h} V ' + ' '.join(vrow))
