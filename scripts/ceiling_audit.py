"""ceiling_audit.py - the arithmetic behind docs/ceiling-audit.md (2026-12-04).

CPU only. Reads the tensor censuses produced by scripts/ptq_census.py and the per-format
rates in results/raw/ffn-r4/fmt.log, and re-derives:

  1. the per-token byte identity at 500K,
  2. the efficiency against the byte ceiling and against the achievable ceiling,
  3. the row arithmetic (bytes/row, ns/row, break-even rate) for each format,
  4. the attention-swap range (7.26 -> 4.25 bpw),
  5. the KV ladder (80 B -> 72 B -> K9/V40),
  6. the m=1 token cell in the two rate states.

    python scripts/ceiling_audit.py --out results/raw/ceiling-audit/audit.txt
"""
import argparse
import json
import os

CENSUS = {
    "base": "results/raw/ceiling-audit/census-Inkling-2-Mini-UD-IQ2_XXS.json",
    "f16": "results/raw/ceiling-audit/census-inkling-ptqF16.json",
    "an": "results/raw/ceiling-audit/census-inkling-ptqAn.json",
}

PEAK = 320.0
LADDER = 316.9          # no-decode 16 B/lane, ffn-r4 ladder.log
# per-format GEMV rates, results/raw/ffn-r4/fmt.log (128 MB, 300 dispatches, median)
FMT = {                 # name: (bpw, bytes/row at 3072, GB/s)
    "q8_0":   (9.00, 3456, 247.9),
    "q6_K":   (6.56, 2520, 229.4),
    "q5_K":   (5.50, 2112, 199.5),
    "q4_K":   (4.50, 1728, 102.3),
    "IQ2_XXS": (2.125, 816, 139.3),
}
IQ2_MEAS = 139.3        # fmt.log reference (same session as the other formats)
IQ2_GOOD = 195.6        # ladder.log cold, same binary
Q4K = 102.3             # measured 4-bit floor (the q4_K kernel is 32% of peak)
Q4K_GOOD = 200.0        # what a q4_K kernel at q8_0's lane map would plausibly do
ATTN_MIX = 224.0        # bench mix: 65% Q8_0, 17% Q6_K, 9% Q5_K, 6% Q4_K of the store bytes
ATTN_ENGINE = 86.0      # m=1 phase slope at 128K: 14.5 ms for 1.244 GB
KV_RATE = 267.0
SCORE_RATE = 237.0

N_KEYS = 500_114
N_KV = 8
KV_B = 80
GLOBAL_VISITS = 8
SWA_VISITS = 40
SWA_KEYS = 1024
SCORE_PLANE = 0.776e9


def kv_gb(cell_b, with_swa=False):
    g = GLOBAL_VISITS * N_KV * N_KEYS * cell_b * 2
    s = SWA_VISITS * N_KV * SWA_KEYS * cell_b * 2 if with_swa else 0
    return (g + s) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/raw/ceiling-audit/audit.txt")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    c = {k: json.load(open(v)) for k, v in CENSUS.items()}
    L = []

    def p(s=""):
        L.append(s)
        print(s)

    base_w = c["base"]["gb_per_token"]
    kv = kv_gb(KV_B)
    score = SCORE_PLANE / 1e9
    tok = base_w + kv + score

    p("== token identity (500K, m=1) ==")
    for k, v in c["base"]["terms"].items():
        p(f"  {k:8s} {v['gb_per_token']:.4f} GB/token  {v['bpw']:6.3f} bpw")
    p(f"  weights {base_w:.4f}  (sum of the terms above)")
    p(f"  KV K+V  {kv:.4f} global (+{kv_gb(KV_B, True)-kv:.4f} SWA)")
    p(f"  score plane (write+read, 8 global visits) {score:.4f}")
    p(f"  token   {tok:.4f} GB")
    p("  the brief's breakdown double-counts control (inside weights) and omits the plane:")
    p("    2.812 + 0.86 + 5.12 + 0.34 = 9.13 GB, 0.42 above the measured 8.71")

    p()
    p("== two ceilings, and efficiency ==")
    byte_ms = tok / LADDER * 1000
    best_ms = (base_w / IQ2_GOOD + kv / KV_RATE + score / SCORE_RATE) * 1000
    cons_ms = (base_w / IQ2_MEAS + kv / KV_RATE + score / SCORE_RATE) * 1000
    p(f"  byte ceiling (all bytes at the 316.9 ladder): {byte_ms:5.1f} ms = {1000/byte_ms:4.1f} tok/s")
    p(f"  best measured rate per term:                {best_ms:5.1f} ms = {1000/best_ms:4.1f} tok/s")
    p(f"  conservative (fmt.log weights 139.3):       {cons_ms:5.1f} ms = {1000/cons_ms:4.1f} tok/s")
    for name, ms in [("52.2", 52.2), ("57.0", 57.0), ("63.6", 63.6), ("78.0", 78.0)]:
        r = tok * 1000 / ms
        p(f"    {name:5s} ms  {r:6.1f} GB/s  {100*r/PEAK:4.1f}% of 320  "
          f"{100*best_ms/ms:3.0f}% of best ceiling  {100*cons_ms/ms:3.0f}% of conservative")

    p()
    p("== the row arithmetic (3072 values/row) ==")
    ref = FMT["IQ2_XXS"]
    ref_ns = ref[1] / ref[2]
    p(f"  IQ2_XXS: {ref[0]} bpw, {ref[1]} B/row, {ref[2]} GB/s -> {ref_ns:.2f} ns/row")
    p(f"  {'format':8s} {'bpw':>5s} {'B/row':>6s} {'GB/s':>7s} {'ns/row':>7s} {'vs IQ2':>7s} {'rate to tie':>12s}")
    for name, (bpw, bpr, gbs) in FMT.items():
        ns = bpr / gbs
        need = bpr / ref_ns
        p(f"  {name:8s} {bpw:5.2f} {bpr:6d} {gbs:7.1f} {ns:7.2f} {ns/ref_ns:6.2f}x "
          f"{need:7.1f} GB/s ({100*need/PEAK:3.0f}%)")

    p()
    p("== the attention swap: 7.26 -> 4.25 bpw is a 1.73x byte cut ==")
    attn = c["base"]["terms"]["attn"]["gb_per_token"]
    an_attn = c["an"]["terms"]["attn"]["gb_per_token"]
    p(f"  current attention {attn:.4f} GB at {ATTN_ENGINE:.0f}-{ATTN_MIX:.0f} GB/s "
      f"= {attn/ATTN_ENGINE*1000:.1f}-{attn/ATTN_MIX*1000:.1f} ms")
    p(f"  IQ4_XS attention  {an_attn:.4f} GB at {Q4K:.1f}-{Q4K_GOOD:.0f} GB/s "
      f"= {an_attn/Q4K*1000:.1f}-{an_attn/Q4K_GOOD*1000:.1f} ms")
    p(f"  break-even r_new = {an_attn/attn:.3f} x r_current: "
      f"{an_attn/attn*ATTN_ENGINE:.0f} GB/s (engine rate) .. {an_attn/attn*ATTN_MIX:.0f} GB/s (bench mix)")

    p()
    p("== KV ladder (K+V, 8 global visits) ==")
    for name, cell in [("engine 80 B cell", 80.0), ("72 B repack (bit-exact)", 72.0),
                       ("K9/V40 (97.26/2 per tensor)", 48.63)]:
        g = kv_gb(cell)
        p(f"  {name:30s} {cell:6.2f} B -> {g:6.3f} GB  at {KV_RATE:.0f} = {g/KV_RATE*1000:5.2f} ms")

    p()
    p("== the m=1 token cell in the two rate states (KV 267, score 237) ==")
    exp = c["base"]["terms"]["experts"]["gb_per_token"]
    head = c["base"]["terms"]["head"]["gb_per_token"]
    ctl = c["base"]["terms"]["loop"]["gb_per_token"]
    ffn = c["base"]["terms"]["ffn"]["gb_per_token"]
    an_ctl = c["an"]["terms"]["loop"]["gb_per_token"]
    head_r = 139.3
    fixed = 247.9
    w_base_lo = attn / ATTN_ENGINE + exp / IQ2_MEAS + head / head_r + ctl / fixed + ffn / fixed
    w_base_hi = attn / ATTN_MIX + exp / IQ2_MEAS + head / head_r + ctl / fixed + ffn / fixed
    w_an_lo = an_attn / Q4K + exp / IQ2_MEAS + head / head_r + an_ctl / fixed + ffn / fixed
    w_an_hi = an_attn / Q4K_GOOD + exp / IQ2_MEAS + head / head_r + an_ctl / fixed + ffn / fixed
    k9 = kv_gb(48.63)
    rows = [
        ("baseline", base_w, kv, w_base_lo, w_base_hi),
        ("+ An", c["an"]["gb_per_token"], kv, w_an_lo, w_an_hi),
        ("+ K9/V40", base_w, k9, w_base_lo, w_base_hi),
        ("+ both", c["an"]["gb_per_token"], k9, w_an_lo, w_an_hi),
    ]
    p(f"  {'recipe':10s} {'GB':>6s} {'weights ms':>12s} {'token ms':>12s} {'tok/s':>10s}")
    for name, wgb, kvb, wlo, whi in rows:
        gb = wgb + kvb + score
        tlo = wlo * 1000 + kvb / KV_RATE * 1000 + score / SCORE_RATE * 1000
        thi = whi * 1000 + kvb / KV_RATE * 1000 + score / SCORE_RATE * 1000
        p(f"  {name:10s} {gb:6.3f} {wlo*1000:5.1f}-{whi*1000:5.1f} {tlo:6.1f}-{thi:6.1f} "
          f"{1000/tlo:5.1f}-{1000/thi:5.1f}")

    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
