#!/usr/bin/env python3
"""Byte model for cross-layer KV sharing at 500K (docs/kv-synthesis.md).

Two accountings:
  slot  - distinct cache slots x per-slot bytes (the cross-pass note's model)
  read  - one full cache read per global visit (8 visits), which is what decode
          actually streams

The KV table uses the measured allocation geometry (500,736 cells, 550.125 MiB
per global layer). The per-token model uses the cross-pass note's 576.0 MB per
slot at 500,000 tokens so the numbers stay comparable (0.15% below 576.85).
"""
SLOT_MB = 576.0e6       # per global slot, per-token model at 500K
SLOT_MIB = 550.125      # measured allocation per global layer at -c 500512
SWA_ALLOC_MIB = 56.25   # measured SWA cache (40 x 1280 cells)
SWA_READ_MB = 47.2e6    # 40 SWA visits x 1.18 MB
GLOBAL_VISITS = 8       # layer 5 once, 11 x3, 17 x3, 23 once
WEIGHTS = 2810.7e6      # docs/loop-reuse.md exact visit-weighted total
KV_PROJ = 5359616       # one layer's wk+wv+convs+norms, from the GGUF offsets
BW = 255e9

modes = {
    'none':    dict(slots=8, wcut=0.0),
    'global':  dict(slots=4, wcut=0.0),
    'global2': dict(slots=3, wcut=3*KV_PROJ),
    'global1': dict(slots=1, wcut=9*KV_PROJ),
}

print(f"{'mode':8} {'slots':>5} {'KV MiB':>9} {'slot MB/tok':>12} {'slot tok/s':>10} "
      f"{'read MB/tok':>12} {'read tok/s':>10}")
for name, m in modes.items():
    kv_mib = m['slots']*SLOT_MIB + SWA_ALLOC_MIB
    w = WEIGHTS - m['wcut']
    slot_mb = w + m['slots']*SLOT_MB + SWA_READ_MB
    read_mb = w + GLOBAL_VISITS*SLOT_MB + SWA_READ_MB
    print(f"{name:8} {m['slots']:>5} {kv_mib:>9.2f} {slot_mb/1e6:>12.1f} {BW/slot_mb:>10.1f} "
          f"{read_mb/1e6:>12.1f} {BW/read_mb:>10.1f}")

print()
for a, b in (('global', 'global2'), ('global', 'global1')):
    print(f"{a}->{b}: saves {(modes[a]['slots']-modes[b]['slots'])*SLOT_MIB:.1f} MiB KV, "
          f"{modes[b]['wcut']/1e6:.1f} MB/token of K/V projection weights")
