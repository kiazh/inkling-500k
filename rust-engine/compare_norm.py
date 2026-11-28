import json
import math
import struct
import sys

MODEL = r"models\Inkling-2-Mini-UD-IQ2_XXS.gguf"


def read_gguf_f32(name):
    f = open(MODEL, "rb")
    f.read(4)
    f.read(4)
    nt = struct.unpack("<Q", f.read(8))[0]
    nkv = struct.unpack("<Q", f.read(8))[0]

    def rdstr():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    align = 32

    def rdval(t):
        if t == 0: return struct.unpack("<B", f.read(1))[0]
        if t == 1: return struct.unpack("<b", f.read(1))[0]
        if t == 2: return struct.unpack("<H", f.read(2))[0]
        if t == 3: return struct.unpack("<h", f.read(2))[0]
        if t == 4: return struct.unpack("<I", f.read(4))[0]
        if t == 5: return struct.unpack("<i", f.read(4))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return struct.unpack("<?", f.read(1))[0]
        if t == 8: return rdstr()
        if t == 9:
            at = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            return [rdval(at) for _ in range(n)]
        if t == 10: return struct.unpack("<Q", f.read(8))[0]
        if t == 11: return struct.unpack("<q", f.read(8))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        raise Exception(t)

    for _ in range(nkv):
        k = rdstr()
        t = struct.unpack("<I", f.read(4))[0]
        v = rdval(t)
        if k == "general.alignment":
            align = v
    infos = {}
    for _ in range(nt):
        nm = rdstr()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        ty = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        infos[nm] = (dims, ty, off)
    pos = f.tell()
    pos = (pos + align - 1) // align * align
    dims, ty, off = infos[name]
    assert ty == 0, (name, ty)
    n = 1
    for d in dims:
        n *= d
    f.seek(pos + off)
    return list(struct.unpack("<%df" % n, f.read(n * 4)))


def load(path):
    b = open(path, "rb").read()
    return list(struct.unpack("<%df" % (len(b) // 4), b))


def main():
    emb_path = sys.argv[1]
    state_paths = sys.argv[2:]
    states = [load(p) for p in state_paths]
    n = len(states[0])
    q = read_gguf_f32("output_res_query.weight")
    w = read_gguf_f32("output_norm.weight")
    inv = [1.0 / math.sqrt(sum(v * v for v in s) / n + 1e-6) for s in states]
    sc = [sum(s[i] * q[i] for i in range(n)) * inv[k] / math.sqrt(n) for k, s in enumerate(states)]
    m = max(sc)
    den = sum(math.exp(s - m) for s in sc)
    p = [math.exp(s - m) / den for s in sc]
    mix = [sum(p[k] * states[k][i] * inv[k] for k in range(len(states))) for i in range(n)]
    s2 = sum(v * v for v in mix)
    inn = 1.0 / math.sqrt(s2 / n + 1e-6)
    x = [mix[i] * inn * w[i] for i in range(n)]
    j = json.load(open(emb_path))
    e = j[0]["embedding"]
    if isinstance(e[0], list):
        e = e[0]
    ma = max(abs(e[i] - x[i]) for i in range(n))
    pk = max(abs(v) for v in x)
    dot = sum(e[i] * x[i] for i in range(n))
    ne = math.sqrt(sum(v * v for v in e))
    nx = math.sqrt(sum(v * v for v in x))
    print("states=%d max_abs=%.6e rel=%.6e cos=%.9f" % (len(states), ma, ma / pk, dot / ne / nx))
    print("llama", e[:4])
    print("ours ", x[:4])


if __name__ == "__main__":
    main()
