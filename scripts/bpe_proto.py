"""Prototype of the Inkling 2 byte-level BPE encoder (CPU only).

Validates against fixtures/prompt-500k.ids, which was produced by
build/b12810-vulkan/llama-tokenize.exe. No GPU, no inference.
"""
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\kiash\inkling-500k")
MODEL = ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"


def rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def rd_val(f, t):
    if t == 8:
        return rd_str(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        return [rd_val(f, et) for _ in range(n)]
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def load_vocab():
    f = open(MODEL, "rb")
    assert f.read(4) == b"GGUF"
    f.read(4)
    struct.unpack("<Q", f.read(8))[0]
    nkv = struct.unpack("<Q", f.read(8))[0]
    meta = {}
    want = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"}
    for _ in range(nkv):
        k = rd_str(f).decode()
        t = struct.unpack("<I", f.read(4))[0]
        if k in want:
            meta[k] = rd_val(f, t)
        else:
            if t == 8:
                f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                if et == 8:
                    for _ in range(n):
                        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                else:
                    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                          10: 8, 11: 8, 12: 8}[et]
                    f.seek(sz * n, 1)
            else:
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                      10: 8, 11: 8, 12: 8}[t]
                f.seek(sz, 1)
    tokens = [t.decode("utf-8") for t in meta["tokenizer.ggml.tokens"]]
    merges = [tuple(m.decode("utf-8").split(" ")) for m in meta["tokenizer.ggml.merges"]]
    return tokens, merges


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + \
        list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_ENC = bytes_to_unicode()


def to_symbols(text):
    return [BYTE_ENC[b] for b in text.encode("utf-8")]


class Encoder:
    def __init__(self, tokens, merges):
        self.tokens = tokens
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.cache = {}

    def bpe(self, chunk):
        if chunk in self.cache:
            return self.cache[chunk]
        word = to_symbols(chunk)
        # GPT-2 algorithm with (symbol, original_length) pairs
        parts = list(word)
        while len(parts) > 1:
            best = None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            _, i = best
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        self.cache[chunk] = parts
        return parts

    def encode(self, text, splitter):
        out = []
        for chunk in splitter(text):
            if not chunk:
                continue
            for s in self.bpe(chunk):
                out.append(self.vocab[s])
        return out


# candidate pre-tokenizers
PAT_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
PAT_LLAMA3 = r"[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"


def main():
    tokens, merges = load_vocab()
    print(f"vocab={len(tokens)} merges={len(merges)}")
    enc = Encoder(tokens, merges)
    text = (ROOT / "fixtures" / "prompt-500k.txt").read_text(encoding="utf-8")
    raw = (ROOT / "fixtures" / "prompt-500k.ids").read_bytes()
    want = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
    print(f"text chars={len(text)} reference ids={len(want)}")

    try:
        import regex
        print("using regex module")
        def split_pat(p):
            r = regex.compile(p)
            return lambda s: (m.group(0) for m in r.finditer(s))
    except ImportError:
        print("NO regex module; using re fallback")
        def split_pat(p):
            p2 = p.replace(r"\p{L}", r"[^\W\d_]").replace(r"\p{N}", r"\d")
            r = re.compile(p2)
            return lambda s: (m.group(0) for m in r.finditer(s))

    for name, pat in (("gpt2", PAT_GPT2), ("llama3", PAT_LLAMA3)):
        got = enc.encode(text[:20000], split_pat(pat))
        n = min(len(got), len(want))
        first_bad = next((i for i in range(n) if got[i] != want[i]), None)
        print(f"{name}: first20={got[:20]} match={first_bad is None} first_bad={first_bad}")
        if first_bad is not None:
            print("  want", want[max(0, first_bad - 3):first_bad + 4])
            print("  got ", got[max(0, first_bad - 3):first_bad + 4])


if __name__ == "__main__":
    main()
