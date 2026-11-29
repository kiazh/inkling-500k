#!/usr/bin/env python3
"""Write an identity KV synthesis file: K and V are copied unchanged.

Used as a plumbing check: with this file the shared-target path must give the
same PPL as plain sharing (no correction).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from kv_synth_fit import write_corr

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--targets', type=int, nargs='+', required=True)
ap.add_argument('--n-head', type=int, default=8)
ap.add_argument('--head-dim', type=int, default=128)
args = ap.parse_args()

I = np.eye(args.head_dim, dtype=np.float32)
z = np.zeros(args.head_dim, dtype=np.float32)

entries = []
for tgt in args.targets:
    heads = [(I.copy(), z.copy(), I.copy(), z.copy()) for _ in range(args.n_head)]
    entries.append((tgt, args.n_head, args.head_dim, heads))

write_corr(args.out, entries)
print(f'wrote {args.out} targets={args.targets} bytes={os.path.getsize(args.out)}')
