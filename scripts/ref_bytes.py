"""Side-by-side byte and rate audit: our 500K decode vs arXiv:2611.29092 (M6 SRFT).

CPU only. Every constant is tagged with where it came from:
  [L] literature / model card / paper text
  [M] measured on this box (cited doc)
  [A] arithmetic from the above

Run: python scripts/ref_bytes.py
"""
from __future__ import annotations

import json
import os

N_OURS = 500_000
N_THEIRS = 524_288
PEAK_OURS = 315.0   # GB/s, measured ladder (docs/above-ceiling.md, 'ladder 141.5 vs 315.4')
PEAK_THEIRS = 150.0  # GB/s, paper abstract, "150 GB/s DRAM"

# ---- their tensors, model card mlx-community/Inkling-2-Mini-oQ4e-mtp [L] ----
VOCAB, H, LAYERS = 201_024, 2304, 24
NQ, NKV, D = 24, 8, 128
EXPERTS, TOPK, INTER = 128, 8, 1152
VISITS = 48                    # 6 prelude + 3x12 looped + 6 postlude [L]
GLOBAL_VISITS = 8              # one per 6-layer block [L]
SLIDING_VISITS = 40
W = 1024                       # sliding window and banded-bias extent [L]

# per-tensor storage bits/weight, model card table [L]
BITS = dict(nvfp4=4.50, aff4=4.50, aff8=8.50, bf16=16.0, f32=32.0)

# ---- their KV, paper Sec. III-A/III-C and src/kv_lm2_metal.py [L] ----
K_CODE_B, K_SCALE_B, V_CODE_B = 32, 2, 32     # per 128-coord head vector
KV_B_PER_KEY_HEAD = K_CODE_B + K_SCALE_B + V_CODE_B   # 66

# ---- our engine, docs/above-ceiling.md and the 500K cell [M]/[A] ----
OUR_WEIGHTS_GB = 8.70 - 5.128                  # charter cell total minus KV
OUR_KV_B_PER_KEY_HEAD = 160                    # 80 K + 80 V, 8 heads x 8 banks
OUR_DISPATCH_128K = 2912
OUR_BARRIERS_128K = 1675
DISPATCH_US, BARRIER_US = 1.23, 3.7            # marginal, docs/terms-5.md [M]


def gb(x: float) -> str:
    return f"{x:.3f}"


def expert_visit_bytes(bits: float) -> float:
    params = TOPK * 3 * H * INTER
    return params * bits / 8


def attn_visit_params() -> int:
    q = H * NQ * D
    k = H * NKV * D
    v = H * NKV * D
    o = NQ * D * H
    rel = H * 384       # attn_rel.weight, 16 x 24 heads [L: our GGUF has [2304,384]]
    return q + k + v + o + rel


def main() -> None:
    print("=" * 78)
    print("REFERENCE ENGINE AUDIT  arXiv:2611.29092  (Inkling-2-Mini, M6, 512K)")
    print("=" * 78)

    # ---------- their weights per token ----------
    exp_b = GLOBAL_VISITS * 0 + VISITS * expert_visit_bytes(BITS["nvfp4"])
    attn_b = VISITS * attn_visit_params() * BITS["aff8"] / 8
    head_b = VOCAB * H * BITS["aff8"] / 8
    ctrl_b = VISITS * (H * EXPERTS * 4) / 1e9          # router fp32 per visit
    loop_b = 0.42                                       # loop controllers fp32 [A]
    w_theirs = (exp_b + attn_b + head_b) / 1e9 + ctrl_b + loop_b
    print(f"\n[theirs] weights/token  experts {gb(exp_b/1e9)}  attn {gb(attn_b/1e9)}  "
          f"head {gb(head_b/1e9)}  ctrl {gb(ctrl_b+loop_b)}  => {gb(w_theirs)} GB [A]")

    # ---------- their KV per token (512K) ----------
    far = GLOBAL_VISITS * NKV * KV_B_PER_KEY_HEAD * (N_THEIRS - W)
    near = GLOBAL_VISITS * NKV * W * D * 2 * 2          # bf16 K+V
    ring = SLIDING_VISITS * NKV * W * D * 2 * 2
    kv_theirs = (far + near + ring) / 1e9
    print(f"[theirs] KV/token      far {gb(far/1e9)}  near {gb(near/1e9)}  "
          f"sliding-ring {gb(ring/1e9)}  => {gb(kv_theirs)} GB [A]")

    tot_theirs = w_theirs + kv_theirs
    t_theirs = 72.40                                     # ms, Table I [L]
    rate_theirs = tot_theirs / (t_theirs / 1000)
    print(f"[theirs] total {gb(tot_theirs)} GB/token | {t_theirs} ms | "
          f"{rate_theirs:.1f} GB/s = {100*rate_theirs/PEAK_THEIRS:.1f}% of {PEAK_THEIRS:.0f} [A]")
    print(f"[theirs] paper's own best kernel: 73.4 GB/s = "
          f"{100*73.4/PEAK_THEIRS:.1f}% of {PEAK_THEIRS:.0f} [L/A]")

    # marginal KV rate from the 512K -> 1M delta
    far1m = GLOBAL_VISITS * NKV * KV_B_PER_KEY_HEAD * (1_048_576 - W)
    d_kv = (far1m - far) / 1e9
    d_t = 105.08 - 72.40
    print(f"[theirs] marginal KV   d({gb(d_kv)} GB)/d({d_t:.2f} ms) = "
          f"{d_kv/(d_t/1000):.1f} GB/s [A]")

    # ---- ours, from the GGUF census over the exact 48-visit schedule [M] ----
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cen = json.load(open(os.path.join(here, "results/raw/ref-engine/gguf-census.json"),
                         encoding="utf-8"))["tensors"]

    def layer_bytes(L: int):
        pre = f"blk.{L}."
        attn = sum(v[2] for k, v in cen.items() if k.startswith(pre + "attn"))
        exps = sum(v[2] for k, v in cen.items() if k.startswith(pre + "ffn") and "exps" in k)
        other = sum(v[2] for k, v in cen.items()
                    if k.startswith(pre) and not k.startswith(pre + "attn") and "exps" not in k)
        return attn, exps, other

    sched = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    assert len(sched) == VISITS
    w_ours = sum((lambda a, e, o: a + e * TOPK / EXPERTS + o)(*layer_bytes(L))
                 for L in sched) / 1e9
    head_ours = cen["output.weight"][2] / 1e9
    w_ours += head_ours
    kv_ours = GLOBAL_VISITS * NKV * OUR_KV_B_PER_KEY_HEAD * N_OURS / 1e9
    print(f"\n[ours]   weights/token {gb(w_ours)} GB [M] = 48-visit census + head {gb(head_ours)}; "
          f"experts {gb(sum(layer_bytes(L)[1]*TOPK/EXPERTS for L in sched)/1e9)} [M]")
    print(f"[ours]   KV/token {gb(kv_ours)} GB = 8 banks x 8 heads x {OUR_KV_B_PER_KEY_HEAD} B "
          f"x {N_OURS} [A]")
    tot_ours = w_ours + kv_ours
    for ms in (66.0, 95.0):
        r = tot_ours / (ms / 1000)
        print(f"[ours]   {gb(tot_ours)} GB/token (tensors) | {ms:.0f} ms | {r:.1f} GB/s = "
              f"{100*r/PEAK_OURS:.1f}% of {PEAK_OURS:.0f} [A]")
    print(f"[ours]   brief cell 8.18 GB / 66-95 ms = 86-124 GB/s = 27-39% [M/A]")
    print(f"[ours]   charter cell 8.70 GB / 52.2 ms = 166.7 GB/s = 52.9% [M/A]")
    print(f"[ours]   dispatch {OUR_DISPATCH_128K} kernels + {OUR_BARRIERS_128K} barriers "
          f"= {(OUR_DISPATCH_128K*DISPATCH_US + OUR_BARRIERS_128K*BARRIER_US)/1000:.1f} ms [M/A]")

    # ---------- the 80% audit ----------
    print("\n" + "-" * 78)
    print("WHERE 80% COMES FROM")
    print("-" * 78)
    print(f"13.81 tok/s x 8.70 GB (our bytes)      = {13.81*8.70:.0f} GB/s = "
          f"{100*13.81*8.70/PEAK_THEIRS:.0f}% of 150   <- the 80% claim [A]")
    print(f"13.81 tok/s x {gb(tot_theirs)} GB (their bytes) = {13.81*tot_theirs:.0f} GB/s = "
          f"{100*13.81*tot_theirs/PEAK_THEIRS:.0f}% of 150   <- their real rate [A]")
    print(f"our 8.18 GB / 66..95 ms                = {8.18/0.095:.0f}..{8.18/0.066:.0f} GB/s "
          f"= {100*8.18/0.095/PEAK_OURS:.0f}..{100*8.18/0.066/PEAK_OURS:.0f}% of 315 [A]")
    print(f"absolute-rate ratio (our best vs theirs) = {166.7/rate_theirs:.2f}x [A]")
    print(f"byte ratio ours/theirs (8.18/6.108)     = {8.18/tot_theirs:.2f}x [A]")
    print(f"peak ratio 315/150                      = {PEAK_OURS/PEAK_THEIRS:.2f}x [A]")
    print(f"product (the whole '2-3x gap')          = "
          f"{(8.18/tot_theirs)*(PEAK_OURS/PEAK_THEIRS):.2f}x [A]")

    # ---------- what 66 B/key would buy us ----------
    kv66 = 66 / OUR_KV_B_PER_KEY_HEAD * kv_ours
    tot66 = w_ours + kv66
    print("\n" + "-" * 78)
    print("EXPERIMENT R1 PREDICTION (container only: 160 -> 66 B/key)")
    print("-" * 78)
    print(f"tensor bytes/token {gb(tot_ours)} -> {gb(tot66)} GB (-{100*(1-tot66/tot_ours):.0f}%)")
    print(f"term model: KV 20.1 -> {20.1*kv66/kv_ours:.1f} ms; token 63.6 -> "
          f"{63.6-20.1+20.1*kv66/kv_ours:.1f} ms = {1000/(63.6-20.1+20.1*kv66/kv_ours):.1f} tok/s")
    print(f"            good window 52.2 -> {52.2-20.1+20.1*kv66/kv_ours:.1f} ms = "
          f"{1000/(52.2-20.1+20.1*kv66/kv_ours):.1f} tok/s")
    print(f"  reference: 13.81 tok/s. Gate >= 20 tok/s. Falsifier <= 16 tok/s.")

    # ---------- per-tensor appendix ----------
    print("\n" + "-" * 78)
    print("PER-TENSOR FORMAT (theirs [L] vs ours [M, GGUF census])")
    print("-" * 78)
    rows = [
        ("8 routed experts, w1+w3+w2 (per visit)", "NVFP4 g16 4.50 b/w", f"{expert_visit_bytes(4.5)/1e6:.1f} MB"),
        ("attention q/k/v/o + rel (per visit)", "affine 8-bit g64 8.50 b/w",
         f"{attn_visit_params()*8.5/8/1e6:.1f} MB"),
        ("dense / shared expert", "none (n_shared_experts=0)", "none"),
        ("router", "FP32 32 b/w", f"{H*EXPERTS*4/1e6:.2f} MB"),
        ("lm head", "affine 8-bit g64 8.50 b/w", f"{head_b/1e9*1000:.0f} MB"),
    ]
    for r in rows:
        print(f"  {r[0]:38s} {r[1]:26s} {r[2]:>9s}")
    print("  ours: experts IQ2_XXS 2.06 + IQ1_S 1.56 (1.79-2.25 b/w), attn q8_0 8.50,")
    print("        head iq4_xs 4.25, router f32; experts/token 0.920 GB [M]")


if __name__ == "__main__":
    main()
