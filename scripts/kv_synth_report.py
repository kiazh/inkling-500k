#!/usr/bin/env python3
"""Compact per-head summary of the KV synthesis fit for the docs."""
import json
import sys

for name in sys.argv[1:]:
    d = json.load(open(name))
    print(f"{name}: src {d['src']} targets {d['targets']} n_kv {d['n_kv']}")
    for tgt, pair in sorted(d['pairs'].items(), key=lambda kv: int(kv[0])):
        for r in ('4', '8'):
            ks = [pair[str(h)]['rank'][r]['k_relerr'] for h in range(8)]
            vs = [pair[str(h)]['rank'][r]['v_relerr'] for h in range(8)]
            print(f"  L{d['src']}->L{tgt} r{r}: K mean {sum(ks)/8:.3f} worst {max(ks):.3f} (h{ks.index(max(ks))})"
                  f" | V mean {sum(vs)/8:.3f} worst {max(vs):.3f} (h{vs.index(max(vs))})")
        kf = [pair[str(h)]['k_relerr_full'] for h in range(8)]
        vf = [pair[str(h)]['v_relerr_full'] for h in range(8)]
        ki = [pair[str(h)]['k_relerr_identity'] for h in range(8)]
        vi = [pair[str(h)]['v_relerr_identity'] for h in range(8)]
        kc = [pair[str(h)]['k_cos_src_tgt'] for h in range(8)]
        print(f"  L{d['src']}->L{tgt} full rank: K mean {sum(kf)/8:.3f} worst {max(kf):.3f}"
              f" | V mean {sum(vf)/8:.3f} worst {max(vf):.3f}")
        print(f"  L{d['src']}->L{tgt} identity: K mean {sum(ki)/8:.3f} | V mean {sum(vi)/8:.3f}"
              f" | K cos {sum(kc)/8:.4f}")
