import struct, sys, os

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256+n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

BYTE_DEC = {v: k for k, v in bytes_to_unicode().items()}

def load_tokens(path):
    f = open(path, 'rb')
    def rd(n): return f.read(n)
    def rstr():
        l = struct.unpack('<Q', rd(8))[0]
        return rd(l).decode('utf-8', 'replace')
    def rval(t):
        if t == 8: return rstr()
        if t == 9:
            at = struct.unpack('<I', rd(4))[0]
            n = struct.unpack('<Q', rd(8))[0]
            return [rval(at) for _ in range(n)]
        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        b = rd(sz[t])
        if t == 4: return struct.unpack('<i', b)[0]
        if t == 5: return struct.unpack('<I', b)[0]
        if t == 6: return struct.unpack('<f', b)[0]
        if t == 7: return bool(b[0])
        if t == 10: return struct.unpack('<q', b)[0]
        if t == 11: return struct.unpack('<Q', b)[0]
        if t == 12: return struct.unpack('<d', b)[0]
        return b
    magic = rd(4); ver = struct.unpack('<I', rd(4))[0]
    nt = struct.unpack('<Q', rd(8))[0]; nkv = struct.unpack('<Q', rd(8))[0]
    tokens = None
    for _ in range(nkv):
        k = rstr(); t = struct.unpack('<I', rd(4))[0]; v = rval(t)
        if k == 'tokenizer.ggml.tokens': tokens = v
    if tokens is None:
        raise SystemExit('no tokenizer.ggml.tokens')
    return tokens

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=r'C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf')
    ap.add_argument('--ids', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--n', type=int, default=0)
    a = ap.parse_args()
    tokens = load_tokens(a.model)
    if not a.ids.endswith('.txt'):
        raw = open(a.ids, 'rb').read()
        ids = list(struct.unpack('<%dI' % (len(raw)//4), raw))
    else:
        ids = [int(x) for x in open(a.ids).read().split()]
    if a.n: ids = ids[:a.n]
    out = bytearray()
    for i in ids:
        if i < len(tokens):
            s = tokens[i]
            for ch in s:
                out.append(BYTE_DEC.get(ch, ord('?')))
        else:
            out.extend(b'<|special:%d|>' % i)
    text = out.decode('utf-8', 'replace')
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(text)
    sys.stdout.write(text)
    sys.stdout.write('\n')
    sys.stdout.write(f'[tokens={len(ids)} chars={len(text)}]\n')

if __name__ == '__main__':
    main()
