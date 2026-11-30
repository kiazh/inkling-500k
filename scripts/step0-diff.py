"""Diff serve step-0 vectors against the live-state prefill probe.

Both files come from the same weights, same ids, same position. serve loads the
checkpoint at 16384 keys and runs one m=1 token; the probe runs a 16385-token
prefill and reads row 16384.

Usage: python scripts/step0-diff.py <serve_prefix> <live_prefix>
"""
import array
import math
import sys


def rd(p):
    a = array.array("f")
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return a


def cmp(name, a, b):
    n = min(len(a), len(b))
    mx = 0.0
    s2 = 0.0
    da = 0.0
    db = 0.0
    dot = 0.0
    for i in range(n):
        x = float(a[i])
        y = float(b[i])
        d = x - y
        mx = max(mx, abs(d))
        s2 += d * d
        da += x * x
        db += y * y
        dot += x * y
    cos = dot / (math.sqrt(da) * math.sqrt(db)) if da > 0 and db > 0 else float("nan")
    same = sum(1 for i in range(n) if a[i] == b[i])
    print(f"{name:28} n={n:6} max_abs {mx:.6e} rms {math.sqrt(s2/n):.6e} "
          f"cos {cos:.9f} bit_equal {same}/{n}")
    return mx, cos


def main():
    sp, lp = sys.argv[1], sys.argv[2]
    sn = rd(sp + ".step0.states.f32")
    ln = rd(lp + ".states.f32")
    print("-- five head-mix rows (x0, blocks0, blocks1, blocks2, prev) --")
    names = ["x0", "blocks[0]", "blocks[1]", "blocks[2]", "prev"]
    worst = 0.0
    for k, nm in enumerate(names):
        mx, _ = cmp(nm, sn[k * 2304:(k + 1) * 2304], ln[k * 2304:(k + 1) * 2304])
        worst = max(worst, mx)
    print(f"worst state row max_abs {worst:.6e}")

    print("\n-- post-norm vector --")
    cmp("finaln", rd(sp + ".step0.finaln.f32"), rd(lp + ".finaln.f32"))

    print("\n-- logits --")
    se = rd(sp + ".step0.raw.f32")
    le = rd(lp + ".logits.f32")
    # the live dump is capped, serve has both raw and capped
    sc = rd(sp + ".step0.logits.f32")
    cmp("capped logits", sc, le)
    cmp("raw vs live capped", se, le)
    tl = sorted(range(len(le)), key=lambda i: -le[i])[:8]
    ts = sorted(range(len(sc)), key=lambda i: -sc[i])[:8]
    print("live top8", [(i, round(le[i], 4)) for i in tl])
    print("serve top8", [(i, round(sc[i], 4)) for i in ts])
    print("top1 match", tl[0] == ts[0])


if __name__ == "__main__":
    main()
