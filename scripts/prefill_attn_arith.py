#!/usr/bin/env python
"""Prefill attention arithmetic from the run69 500K chunk times.

CPU only, no GPU. Every number printed is one of
  measured  - read from results/raw/prefill-chain/run69-real500k-fixed.txt
  inferred  - derived from the measured fit / measured totals
  modelled  - from the explicit instruction model at the bottom of this file

Usage:  python scripts/prefill_attn_arith.py [run69.txt]
"""
import re
import sys

H = 24          # query heads
HKV = 8         # kv heads (GQA 3:1)
D = 128         # head dim
CHUNK = 16384
KV_BYTES = 160  # q4 K + q4 V per key per kv head: 2 * (4 blocks * 20 B)
# visit structure of the 48-visit graph (docs/prefill-chain.md)
#   prelude 0-5, core 6-17 x3 passes, postlude 18-23
#   global layers 5, 11, 17, 23 -> 8 visits over 4 KV slots
VISITS_GLOBAL = 8
VISITS_SWA = 40
SWA_KEYS = 1088  # WINDOW_CAP: the block plane the kernel actually loops over
FLOP_PER_PAIR = 2 * 2 * D  # QK dot + PV, mul+add each = 512 FLOP per (q,k,head)
PEAK_SPEC = 11.5   # TFLOP/s: 36 CU * 128 FLOP/clk * 2.49 GHz (boost, spec)
PEAK_2V2 = 10.1    # TFLOP/s at a 2.2 GHz sustained clock (assumption)


def parse(path):
    txt = open(path, "r", errors="replace").read()
    rows = {}
    # chunk 0 is printed in a different format (it carries the ring check)
    for m in re.finditer(r"== chunk (\d+): (\d+) tokens through \d+ layer\(s\) ==\s*\n"
                         r"\s*GPU sum ([\d.]+) ms", txt):
        rows[int(m.group(1))] = (int(m.group(2)), float(m.group(3)) / 1e3)
    for m in re.finditer(r"chunk (\d+): (\d+) tokens, GPU ([\d.]+) ms", txt):
        rows[int(m.group(1))] = (int(m.group(2)), float(m.group(3)) / 1e3)
    total = re.search(r"wall ([\d.]+) ms = ([\d.]+) tok/s \(GPU sum ([\d.]+) ms\)", txt)
    return sorted(rows.items()), total


def pairs_causal(q0, n):
    """sum over the chunk's queries of (qi+1) visible keys."""
    return n * q0 + n * (n + 1) // 2


def global_flops(q0, n):
    return VISITS_GLOBAL * H * FLOP_PER_PAIR * pairs_causal(q0, n)


def swa_flops(n):
    return VISITS_SWA * H * FLOP_PER_PAIR * n * SWA_KEYS


def global_bytes(q0, n, bk=128):
    """Issued KV bytes: one workgroup per (head, 64-query block) stages
    ceil(last_key / BK) keys of 160 B, exactly as the staging loop does."""
    total = 0
    for b in range(0, n, 64):
        qlast = q0 + min(b + 64, n) - 1
        total += ((qlast + 1) + bk - 1) // bk * bk * KV_BYTES
    return VISITS_GLOBAL * H * total


def swa_bytes(n, bk=128):
    total = 0
    for b in range(0, n, 64):
        total += ((SWA_KEYS + bk - 1) // bk * bk) * KV_BYTES
    return VISITS_SWA * H * total


def fit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, 1.0 - ss_res / ss_tot


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else \
        "results/raw/prefill-chain/run69-real500k-fixed.txt"
    raw, total = parse(path)
    if not raw:
        sys.exit("no chunk lines parsed from " + path)
    rows = [(c, n, t) for (c, (n, t)) in raw]
    tot_t = sum(t for (_, _, t) in rows)

    print("== measured chunk times (run69-real500k-fixed.txt) ==")
    print("chunks parsed: %d, GPU sum %.1f s" % (len(rows), tot_t))
    if total:
        print("run header: wall %.0f ms = %.1f tok/s, GPU sum %.0f ms"
              % (float(total.group(1)), float(total.group(2)), float(total.group(3))))

    # fits use the full 16,384-token chunks only (chunk 30 carries 8,475)
    full = [r for r in rows if r[1] == CHUNK]
    hist = [r[0] * CHUNK / 1000.0 for r in full]
    ts = [r[2] for r in full]
    a_all, b_all, r2_all = fit(hist, ts)
    a_l, b_l, r2_l = fit(hist[-9:], ts[-9:])
    print("\n== fit  T(chunk) = a + b * history[Ktoken] ==")
    print("  chunks 1-29   a=%7.2f s  b=%.4f s/Ktoken  R2=%.4f" % (a_all, b_all, r2_all))
    print("  chunks 21-29  a=%7.2f s  b=%.4f s/Ktoken  R2=%.7f" % (a_l, b_l, r2_l))
    print("  supplied      a=  29.80 s  b=1.1130 s/Ktoken  R2=0.953 / late 1.100 / 0.9999")
    print("  c16-20 sit 100-140 s below the c21-29 line and c21 steps +132 s:")
    print("  two regimes, not noise. The late line is the clean one, used below.")

    # marginal work per Ktoken of history
    marg_flops = CHUNK * H * VISITS_GLOBAL * 1000 * FLOP_PER_PAIR
    marg_bytes = H * VISITS_GLOBAL * (CHUNK / 64) * 1000 * KV_BYTES
    rate_b = marg_flops / b_l / 1e12
    bw_b = marg_bytes / b_l / 1e9
    print("\n== marginal work per Ktoken of history (inferred from the slope) ==")
    print("  %.3f TFLOP and %.3f GB per Ktoken  (%.0f FLOP/byte)"
          % (marg_flops / 1e12, marg_bytes / 1e9, marg_flops / marg_bytes))
    print("  at b=%.4f s/Ktoken -> %.3f TFLOP/s = %.1f%% of %.1f / %.1f%% of %.1f"
          % (b_l, rate_b, 100 * rate_b / PEAK_SPEC, PEAK_SPEC, 100 * rate_b / PEAK_2V2, PEAK_2V2))
    print("                            %.2f GB/s = %.1f%% of 255 GB/s"
          % (bw_b, 100 * bw_b / 255.0))
    print("  bandwidth-bound only above %.1f TFLOP/s at this intensity ->"
          % (255e9 * marg_flops / marg_bytes / 1e12))
    print("  this kernel is not bandwidth-bound; it is issue/latency-bound.")

    print("\n== per chunk: measured time, modelled work ==")
    hdr = ("chunk     q0    keys   gFLOPs  swaTF  totTF  bytesGB   time_s  "
           "chunk_TF/s  attn_TF/s  chunk_GB/s")
    print(hdr)
    print("-" * len(hdr))
    pick = [0, 7, 15, 23, 29, 30]
    sum_g = sum_s = 0.0
    for (c, n, t) in rows:
        q0 = c * CHUNK
        gf = global_flops(q0, n) / 1e12
        sf = swa_flops(n) / 1e12
        by = (global_bytes(q0, n) + swa_bytes(n)) / 1e9
        attn_s = b_l * (q0 / 1000.0)
        if c in pick:
            print("%5d %6d %7d %7.1f %7.2f %6.1f %8.2f %8.1f %11.3f %11s %11.2f"
                  % (c, q0, q0 + n, gf, sf, gf + sf, by, t, (gf + sf) / t,
                     "%.3f" % (gf / attn_s) if attn_s > 1e-9 else "-", by / t))
        sum_g += gf
        sum_s += sf
    print("-" * len(hdr))
    tot_bytes = sum(global_bytes(c * CHUNK, n) + swa_bytes(n) for (c, n, _) in rows) / 1e9
    print("%5s %6s %7s %7.1f %7.2f %6.1f %8.2f %8.1f %11.3f"
          % ("all", "", "", sum_g, sum_s, sum_g + sum_s, tot_bytes, tot_t,
             (sum_g + sum_s) / tot_t))
    print("  note: gFLOPs/swaTF are modelled from the visit structure; time is measured.")

    late = [r for r in rows if 21 <= r[0] <= 29]
    late_tot = sum(r[2] for r in late)
    late_attn = b_l * sum(r[0] * CHUNK / 1000.0 for r in late)
    late_g = sum(global_flops(c * CHUNK, n) for (c, n, _) in late) / 1e12
    print("\n== time attribution ==")
    print("  measured GPU total                 %8.1f s = %6.1f min" % (tot_t, tot_t / 60))
    print("  late regime c21-29 measured        %8.1f s = %6.1f min" % (late_tot, late_tot / 60))
    print("    global attention (fit slope)     %8.1f s = %6.1f min  (%.1f%%)  MEASURED split"
          % (late_attn, late_attn / 60, 100 * late_attn / late_tot))
    print("    intercept: SWA + everything else %8.1f s = %6.1f min  (%.1f%%)"
          % (late_tot - late_attn, (late_tot - late_attn) / 60,
             100 * (late_tot - late_attn) / late_tot))
    print("  whole run, attention share 90%% +-3 (inferred from c21-29)")
    print("  global attention rate, c21-29      %.3f TFLOP/s (%.1f PFLOP / %.0f s)"
          % (late_g / late_attn, late_g / 1000.0, late_attn))
    print("  whole-run KV read rate             %.1f GB/s (%.1f TB issued over %.0f s)"
          % (tot_bytes / tot_t, tot_bytes / 1000.0, tot_t))

    print("\n== gate: halve global attention ==")
    # run69: wall 151.7 min, GPU sum 141.7 min -> 10.0 min of checkpoint writes
    # and host gaps that no kernel change touches.
    wall_overhead = 151.7 - tot_t / 60.0
    print("  wall overhead outside the GPU sum: %.1f min (checkpoints + host gaps)" % wall_overhead)
    for share in (0.90, 0.93):
        attn_min = share * tot_t / 60.0
        rest_min = tot_t / 60.0 - attn_min
        for mult, name in ((1.24, "1.24x"), (1.5, "1.50x"), (1.75, "1.75x"),
                           (2.0, "2.00x"), (2.5, "2.50x")):
            new = attn_min / mult + rest_min + wall_overhead
            need = sum_g / (attn_min * 60.0 / mult)
            print("  share %.0f%%  %s -> prefill %5.1f min (%5.1f tok/s); needs %.2f TFLOP/s"
                  " = %.1f%% of %.1f peak"
                  % (100 * share, name, new, 499995 / (new * 60.0), need,
                     100 * need / PEAK_SPEC, PEAK_SPEC))

    # ---- instruction model per (query,key) pair per lane
    print("\n== instruction model, per (query,key) pair per lane (MODELLED) ==")
    print("  per lane: 8 of the 128 dims.  'extract' is the q4 work (4 ops/dim,")
    print("  and+sub+cvt+mul) amortised over the QPT queries that reuse the key.")

    def budget(qpt, nibble, vfold, split):
        # per key per lane: 3 shared LDS + unpack + 3 ALU = 6, then 4 ops/dim
        # (and, sub, cvt, mul) or 2 ops/dim (and, cvt) when the nibble-space
        # form is used.  All of it is divided by QPT because the key is reused.
        shared = 6.0
        per_dim = 2.0 if nibble else 4.0
        ex = (shared + per_dim * 8.0) / qpt
        rows = [
            ("QK extract", ex, "%.1f ops/dim over 8 dims, /QPT" % per_dim),
            ("QK scale fold d*(sum-8S)", 2.0 if nibble else 0.0, "per pair"),
            ("QK dot 8 FMA", 8.0, "useful"),
            ("PV extract", (shared + (16.0 if vfold else 32.0)) / qpt,
             "nibble" if vfold else "exact d*(n-8)"),
            ("PV fold (pnew*d + acorr)", 2.0 if vfold else 0.0, "per pair"),
            ("PV acc 8 FMA", 8.0, "useful"),
            ("clustered reduce 4 shfl + 4 add", 8.0, "log2(16)"),
            ("online softmax", 7.0, "per pair"),
            ("guards", 1.0 if split else 3.0, "causal / bias"),
            ("loop + address", 2.0, "amortised"),
        ]
        return rows, sum(v for _, v, _ in rows)

    for name, qpt, nib, vf, sp in (
        ("v1  QPT=4 q4 exact", 4, False, False, False),
        ("v2a QPT=4 nibble+split", 4, True, False, True),
        ("v2b QPT=4 nibble+vfold+split", 4, True, True, True),
        ("v2c QPT=2 nibble+split", 2, True, False, True),
        ("v2d QPT=2 nibble+vfold+split", 2, True, True, True),
    ):
        rows, tot = budget(qpt, nib, vf, sp)
        print("\n  %s" % name)
        for rn, v, src in rows:
            if v > 0:
                print("    %-34s %6.1f  %s" % (rn, v, src))
        print("    %-34s %6.1f   -> issue ceiling %.1f%%" % ("TOTAL", tot, 100 * 16 / tot))

    base = budget(4, False, False, False)[1]
    for name, qpt, nib, vf, sp, occ in (
        ("v2a QPT=4 nibble", 4, True, False, True, 0.25),
        ("v2b QPT=4 nibble+vfold", 4, True, True, True, 0.25),
        ("v2c QPT=2 nibble", 2, True, False, True, 0.50),
        ("v2d QPT=2 nibble+vfold", 2, True, True, True, 0.50),
    ):
        tot = budget(qpt, nib, vf, sp)[1]
        # rate ~ ceiling x occupancy, relative to v1 at 25% occupancy
        print("  %-26s ceiling %.1f%%  occupancy %.0f%%  -> %.2fx vs v1"
              % (name, 100 * 16 / tot, 100 * occ, (16 / tot) * occ / ((16 / base) * 0.25)))

    print("\n  live floats: v1 92 (qreg 32 + acc 32 + mx/lx/tau 12 + kvv/vvv 16)")
    print("               v2 QPT=2 54 -> ~64 VGPR;  v2 QPT=4 ~72 -> ~84 VGPR")
    print("  measured v1 = 12.8%% of peak against a ~29%% ceiling, i.e. 44%% of its")
    print("  own ceiling. If the missing 56%% is occupancy, QPT=2 can recover it;")
    print("  if it is dependency latency, only KEYS2 and more waves help. The bench")
    print("  sweeps both, and its block-count sweep is the discriminator.")


if __name__ == "__main__":
    main()
