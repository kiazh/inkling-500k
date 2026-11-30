"""Find the first visit where serve's m=1 token diverges from a live m=N prefill."""
import array
import math
import sys


def rd(p):
    a = array.array("f")
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return a


def cmp(a, b):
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
    return mx, math.sqrt(s2 / n), cos


def main():
    live, serve, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    first = None
    for vi in range(n):
        a = rd(f"{serve}.v{vi:02}.prev.f32")
        b = rd(f"{live}.v{vi:02}.prev.f32")
        mx, rms, cos = cmp(a, b)
        flag = ""
        if mx > 1e-4:
            flag = "  <-- diverge"
            if first is None:
                first = vi
        print(f"visit {vi:02}: max_abs {mx:.4e} rms {rms:.4e} cos {cos:.9f}{flag}")
    print("first diverging visit:", first)


if __name__ == "__main__":
    main()
