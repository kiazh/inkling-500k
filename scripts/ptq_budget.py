"""Bytes/token budget model for docs/ptq-2026.md.

Inputs are the measured per-token terms from scripts/ptq_census.py on
models/Inkling-2-Mini-UD-IQ2_XXS.gguf. All outputs are arithmetic; no kernel, no model.

Usage:
    python scripts/ptq_budget.py [--bw 140]
"""

import argparse

# measured at 2.810 GB/token by scripts/ptq_census.py (census total 2.811)
BASE = {"attn": 1.244, "experts": 0.920, "head": 0.246, "loop": 0.341, "ffn": 0.059}
ATTN_BPW = 7.26
EXP_BPW = 2.37
HEAD_BPW = 4.25
# token-active params, measured by scripts/ptq_census.py. The uniform rows use this
# directly; the per-term rows scale the term bytes by the term's own bpw.
ACTIVE = 4.915e9


def model(attn_bpw=ATTN_BPW, exp_bpw=EXP_BPW, head_bpw=HEAD_BPW,
          f16_control=False, topk=None):
    loop = 0.170 if f16_control else BASE["loop"]
    ffn = 0.030 if f16_control else BASE["ffn"]
    exp = BASE["experts"] * exp_bpw / EXP_BPW
    if topk:
        exp *= topk / 8.0
    return {
        "attn": BASE["attn"] * attn_bpw / ATTN_BPW,
        "experts": exp,
        "head": BASE["head"] * head_bpw / HEAD_BPW,
        "loop": loop,
        "ffn": ffn,
    }


ROWS = [
    ("baseline", dict()),
    ("loop + dense F32->F16 only", dict(f16_control=True)),
    ("attn IQ4_XS 4.25 + F16", dict(attn_bpw=4.25, f16_control=True)),
    ("attn 4.25 + F16 + top-6", dict(attn_bpw=4.25, f16_control=True, topk=6)),
    ("attn Q3_K 3.44 + head IQ3_XXS 3.06 + F16", dict(attn_bpw=3.44, head_bpw=3.06,
                                                      f16_control=True)),
    ("attn IQ3_XXS 3.06 + F16", dict(attn_bpw=3.06, f16_control=True)),
    ("attn 3.06 + F16 + top-6", dict(attn_bpw=3.06, f16_control=True, topk=6)),
    ("experts 4.5 NVFP4, attn 7.26, F16 (excluded)", dict(exp_bpw=4.5, f16_control=True)),
]

UNIFORM = [("uniform 2.25 bpw over all linears", 2.25),
           ("uniform 2.06 bpw over all linears", 2.06)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bw", type=float, default=140.0)
    args = ap.parse_args()
    base = sum(BASE.values())
    print(f"measured baseline {base:.3f} GB/token, {args.bw:.0f} GB/s")
    print(f"token-active params {ACTIVE/1e9:.3f}B")
    print(f"{'scenario':46s} {'attn':>6s} {'exp':>6s} {'head':>6s} {'loop':>6s} {'ffn':>6s} "
          f"{'total':>6s} {'d':>7s} {'ms':>6s} {'tok/s':>6s}")
    for name, kw in ROWS:
        t = model(**kw)
        total = sum(t.values())
        print(f"{name:46s} {t['attn']:6.3f} {t['experts']:6.3f} {t['head']:6.3f} "
              f"{t['loop']:6.3f} {t['ffn']:6.3f} {total:6.3f} {total-base:+7.3f} "
              f"{total/args.bw*1000:6.2f} {args.bw/total:6.1f}")
    for name, bpw in UNIFORM:
        total = ACTIVE * bpw / 8 / 1e9
        print(f"{name:46s} {'-':>6s} {'-':>6s} {'-':>6s} {'-':>6s} {'-':>6s} "
              f"{total:6.3f} {total-base:+7.3f} {total/args.bw*1000:6.2f} {args.bw/total:6.1f}")


if __name__ == "__main__":
    main()
