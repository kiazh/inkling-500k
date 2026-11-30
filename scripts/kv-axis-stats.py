#!/usr/bin/env python3
"""Why the per-channel K scale loses to our per-block-32 scale, on the real dump.

Dequantises results/raw/sparse-128k-final/dump/k.bin (q4_0, 4 blocks of 32 dims
per key, 1 f16 scale per block) and reports the two competing structures:

  * per-token dynamic range: how much does ||K_j|| vary across tokens?
  * per-channel outlier structure: how concentrated is the energy in a few dims?

A per-channel scale over a group of G tokens can only see the second. A per-block
scale inside a token sees both.
"""
import array, os, struct, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = os.path.join(ROOT, "results", "raw", "sparse-128k-final", "dump", "k.bin")
NKV, NMAX, D = 8, 129280, 128


def f16(u):
    return struct.unpack('<e', struct.pack('<H', u))[0]


def main():
    raw = open(K, "rb").read()
    assert len(raw) == 72 * NKV * NMAX, len(raw)
    # per kv head: per-token RMS, per-channel amax, per-channel energy
    for kv in range(2):
        trms = []
        ch_amax = [0.0] * D
        ch_e = [0.0] * D
        blk_amax_ratio = []
        for j in range(0, NMAX, 97):  # stride sample, ~1331 keys
            base = (j * NKV + kv) * 72
            tok = []
            for b in range(4):
                off = base + b * 18
                d = f16(struct.unpack_from("<H", raw, off)[0])
                for i in range(16):
                    byte = raw[off + 2 + i]
                    tok.append(d * ((byte & 0xF) - 8))
                    tok.append(d * ((byte >> 4) - 8))
            trms.append(sum(x * x for x in tok) ** 0.5)
            for x in range(D):
                ch_amax[x] = max(ch_amax[x], abs(tok[x]))
                ch_e[x] += tok[x] * tok[x]
        mu = sum(trms) / len(trms)
        var = sum((x - mu) ** 2 for x in trms) / len(trms)
        ordered = sorted(trms)
        tot_e = sum(ch_e)
        rank = sorted(range(D), key=lambda x: -ch_e[x])
        top1 = sum(ch_e[x] for x in rank[:1]) / tot_e
        top13 = sum(ch_e[x] for x in rank[:13]) / tot_e
        print(
            f"kv{kv}: token RMS mean {mu:.3f} sd {var**0.5:.3f} "
            f"(cv {var**0.5/mu*100:.1f}%) p5 {ordered[len(ordered)//20]:.3f} "
            f"p95 {ordered[-len(ordered)//20]:.3f} ratio {ordered[-len(ordered)//20]/ordered[len(ordered)//20]:.2f}x"
        )
        print(
            f"      channel energy: top1 {top1*100:.1f}% top13(10%) {top13*100:.1f}% of total; "
            f"channel amax spread max/median {max(ch_amax)/sorted(ch_amax)[D//2]:.2f}x"
        )
    # how much of a token's own block amax exceeds the per-channel 32-token-group amax
    clipped = 0
    seen = 0
    # block-level magnitude factor: is there a per-(token, 32-dim block) scale factor?
    import statistics
    blk_rms = [[] for _ in range(4)]
    for j in range(0, NMAX, 97):
        base = (j * NKV + 0) * 72
        for b in range(4):
            d = f16(struct.unpack_from("<H", raw, base + b * 18)[0])
            vals = []
            off = base + b * 18
            for i in range(16):
                byte = raw[off + 2 + i]
                vals.append(d * ((byte & 0xF) - 8))
                vals.append(d * ((byte >> 4) - 8))
            blk_rms[b].append((sum(v * v for v in vals) / len(vals)) ** 0.5)
            clipped += (max(abs(v) for v in vals) / d) if d > 0 else 0.0
            seen += 1
    for b in range(4):
        m = statistics.mean(blk_rms[b])
        s = statistics.pstdev(blk_rms[b])
        print(f"  block{b} RMS mean {m:.2f} sd {s:.2f} cv {s/m*100:.1f}%")
    print(f"mean max |code| per 32-dim block: {clipped/seen:.2f} (full scale is 8)")


if __name__ == "__main__":
    main()



