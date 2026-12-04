"""Aggregate the loop-sparse probe: 16K screen + 500K L11/L17, byte arithmetic."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "results/raw/kv-loopsparse")
FULL_KV = 5.1275       # GB/token, 8 global visits, q4 (measured)
LOOP_KV = FULL_KV * 6 / 8
NONLOOP_KV = FULL_KV * 2 / 8
K9_SCALE = 3.461 / 5.1275  # K9/V40 read / q4 read
PASS_OTHER = 12.8 - FULL_KV  # m=4 pass with KV removed
R = 167.0
A = 3.2138
DRAFT = 0.007
Q4V = 6.15


def load(name):
    p = os.path.join(D, name)
    return json.load(open(p)) if os.path.exists(p) else None


def rows(d):
    """dict (visit, k, variant) -> row."""
    out = {}
    for layer, items in d["visits"].items():
        for it in items:
            out[(layer, it["pass_"], round(it["k"], 3), it["variant"])] = it
    return out


def main():
    s16 = load("screen-16k.json")
    l11 = load("loopsparse-500k-L11.json")
    l17 = load("loopsparse-500k-L17.json")
    r16 = rows(s16) if s16 else {}
    r11 = rows(l11) if l11 else {}
    r17 = rows(l17) if l17 else {}
    ks = [0.05, 0.10, 0.20, 0.30]

    def get(tab, layer, p, k, v="mass"):
        return tab.get((layer, p, round(k, 3), v))

    print("## 500K loop-sparse, mass-preserving update (mean % / worst head %)\n")
    print("| k | L11 p1 | L11 p2 | L17 p1 | L17 p2 | pooled | max p99 | max head |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in ks:
        vals = [get(r11, "L11", 1, k), get(r11, "L11", 2, k),
                get(r17, "L17", 1, k), get(r17, "L17", 2, k)]
        vals = [v for v in vals if v]
        if not vals:
            continue
        means = [v["err"]["mean"] for v in vals]
        pooled = sum(means) / len(means)
        p99 = max(v["err"]["p99"] for v in vals)
        head = max(v["worst_head"] for v in vals)
        print(f"| {k:.0%} | " + " | ".join(f"{m:.2f}" for m in means) +
              f" | **{pooled:.2f}** | {p99:.2f} | {head:.2f} |")
    print()

    if r11:
        print("## 500K variance comparison at k=10 % (mean %)\n")
        print("| visit | mass | freeze | prev | topk_w | cap(mass) | drop(mass) |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for tab, layer, p in ((r11, "L11", 1), (r11, "L11", 2), (r17, "L17", 1), (r17, "L17", 2)):
            m = get(tab, layer, p, 0.10, "mass")
            if not m:
                continue
            row = [get(tab, layer, p, 0.10, v) for v in ("mass", "freeze", "prev", "topk_w")]
            print(f"| {layer} p{p} | " + " | ".join(f"{x['err']['mean']:.2f}" if x else "-" for x in row) +
                  f" | {m['cap']:.3f} | {m['drop']:+.3f} |")
        print()

    print("## 500K pass arithmetic (m=4 pass, 12.8 GB today, R=167 GB/s, A=3.2138, draft 7 ms)\n")
    print("| k | KV q4 | KV K9V40 | pass q4 | pass K9V40 | tok/s q4 | tok/s K9V40 |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for k in ks:
        kv = NONLOOP_KV + LOOP_KV * (1 + 2 * k) / 3
        kv9 = kv * K9_SCALE
        p4 = PASS_OTHER + kv
        p9 = PASS_OTHER + kv9
        t4 = A / (p4 / R + DRAFT)
        t9 = A / (p9 / R + DRAFT)
        print(f"| {k:.0%} | {kv:.3f} | {kv9:.3f} | {p4:.2f} | {p9:.2f} | {t4:.1f} | **{t9:.1f}** |")
    print()
    print(f"gate: mean <= {Q4V}% and <=1.5 % over the full recompute; "
          f"doc U1 stricter: mean <=1 %, p99 <=3 %, worst head <=5 % at <=20 %.")
    print(f"\nfull KV {FULL_KV:.3f} GB; loop visits {LOOP_KV:.3f} GB; non-loop {NONLOOP_KV:.3f} GB; "
          f"pass other {PASS_OTHER:.3f} GB")


if __name__ == "__main__":
    main()
