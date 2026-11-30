import struct, sys, math

def read_f32(p):
    b = open(p, 'rb').read()
    return list(struct.unpack('<%df' % (len(b)//4), b))

def stats(a, b):
    n = min(len(a), len(b))
    md = 0.0; dot = 0.0; na = 0.0; nb = 0.0
    for i in range(n):
        d = abs(a[i]-b[i]); md = max(md, d)
        dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]
    cos = dot / max(na**0.5 * nb**0.5, 1e-30)
    am_a = max(range(len(a)), key=lambda i: a[i])
    am_b = max(range(len(b)), key=lambda i: b[i])
    print(f"{sys.argv[1]} vs {sys.argv[2]}: n={n} max_abs={md:.3e} cos={cos:.12f} argmax {am_a} / {am_b}")

if len(sys.argv) >= 3:
    stats(read_f32(sys.argv[1]), read_f32(sys.argv[2]))
