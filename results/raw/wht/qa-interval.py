import math

def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def fisher(a, b, c, d):
    # two-sided Fisher exact for [[a,b],[c,d]]
    n = a + b + c + d
    row1 = a + b
    col1 = a + c
    def pr(x):
        return math.comb(row1, x) * math.comb(n - row1, col1 - x) / math.comb(n, col1)
    p0 = pr(a)
    tot = 0.0
    for x in range(max(0, col1 - (n - row1)), min(row1, col1) + 1):
        px = pr(x)
        if px <= p0 + 1e-12:
            tot += px
    return p0, tot

print("WHT 6/10 Wilson 95%:", tuple(round(100 * x, 1) for x in wilson(6, 10)))
print("baseline 9/10 Wilson 95%:", tuple(round(100 * x, 1) for x in wilson(9, 10)))
p0, p = fisher(6, 4, 9, 1)
print("Fisher exact two-sided p (6/10 vs 9/10):", round(p, 4))
print("point difference: -30 points; interval excludes 0?",
      wilson(6, 10)[1] < wilson(9, 10)[0])
