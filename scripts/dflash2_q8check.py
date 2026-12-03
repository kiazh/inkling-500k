"""Cross-check the IQ4_XS dequant (used for the borrowed target embed/head)
against the independent Q8_0 GGUF of the same target."""
import json, struct, sys
import numpy as np
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
import dflash2_ref as R

Q8 = r"C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-Unbound-v3-Q8_0.gguf"
INV = r"C:\Users\kiash\inkling-500k\models\dflash2\target_q8_inv.json"


def parse_header(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    f.read(4); nt = struct.unpack("<Q", f.read(8))[0]; nkv = struct.unpack("<Q", f.read(8))[0]
    types = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",8:"s",9:"a",10:"Q",11:"q",12:"d"}
    def rd(t):
        if t == 8:
            n = struct.unpack("<Q", f.read(8))[0]; return f.read(n).decode("utf-8", "replace")
        if t == 9:
            at = struct.unpack("<I", f.read(4))[0]; n = struct.unpack("<Q", f.read(8))[0]
            return [rd(at) for _ in range(n)]
        fmt = {"B":"<B","b":"<b","H":"<H","h":"<h","I":"<I","i":"<i","f":"<f","?":"<?","Q":"<Q","q":"<q","d":"<d"}[types[t]]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    kv = {}
    for _ in range(nkv):
        k = rd(8); t = struct.unpack("<I", f.read(4))[0]; kv[k] = rd(t)
    tens = {}
    for _ in range(nt):
        name = rd(8); nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        ttype = struct.unpack("<I", f.read(4))[0]; off = struct.unpack("<Q", f.read(8))[0]
        tens[name] = (dims, ttype, off)
    align = kv.get("general.alignment", 32)
    pos = f.tell(); pos = (pos + align - 1) // align * align
    return kv, tens, pos

kv, tens, data_start = parse_header(Q8)
print("q8 data_start", data_start, "n_vocab", kv.get("inkling2_loop.vocab_size"))

Q8_BLOCK = 34
def q8_rows(f, off, ids, row_dim=2304):
    nb = row_dim // 32
    out = np.empty((len(ids), row_dim), np.float32)
    for i, r in enumerate(ids):
        f.seek(data_start + off + int(r) * nb * Q8_BLOCK)
        b = np.frombuffer(f.read(nb * Q8_BLOCK), np.uint8).reshape(nb, Q8_BLOCK)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)          # (nb,1)
        q = b[:, 2:].view(np.int8).astype(np.float32)                    # (nb,32)
        out[i] = (d * q).reshape(-1)
    return out

tg = R.Target(R.GGUF_PATH, R.GGUF_INV)
ids = np.array([0, 1, 2, 100, 1000, 5000, 12345, 200000, 200056, 200057])
q8f = open(Q8, "rb")
a = tg.emb_rows(ids)
b = q8_rows(q8f, tens["token_embd.weight"][2], ids)
print(f"{'id':>8} {'rms_iq4':>9} {'rms_q8':>9} {'ratio':>7} {'cos':>8}")
cos_all = []
for i, t in enumerate(ids):
    cos = float(a[i] @ b[i] / (np.linalg.norm(a[i]) * np.linalg.norm(b[i]) + 1e-12))
    cos_all.append(cos)
    print(f"{t:>8} {np.sqrt((a[i]**2).mean()):9.4f} {np.sqrt((b[i]**2).mean()):9.4f} "
          f"{np.sqrt((a[i]**2).mean())/np.sqrt((b[i]**2).mean()):7.4f} {cos:8.5f}")
print("mean cosine", float(np.mean(cos_all)))
# head rows too
ids2 = np.array([0, 25, 198, 5000, 150000])
qh = q8_rows(q8f, tens["output.weight"][2], ids2)
ah = R.deq_iq4_xs(tg._read("output.weight", int(ids2[0]), 1), 1)  # placeholder
cos_h = []
for i, t in enumerate(ids2):
    x = R.deq_iq4_xs(tg._read("output.weight", int(t), 1), 1)[0]
    cos_h.append(float(x @ qh[i] / (np.linalg.norm(x) * np.linalg.norm(qh[i]) + 1e-12)))
print("head row cosines", [round(c, 5) for c in cos_h])
