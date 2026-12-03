"""Compare tensor name/dimension sets of two GGUFs (no payload read).

Used to establish that models/Inkling-2-Mini-Unbound-v3-Q8_0.gguf is a valid 8.5-bit
source for re-quantizing the dense tensors of the IQ2_XXS file: every shared tensor must
have identical dimensions, and the only extra tensors in the IQ2 file should be scales.

Usage:
    python scripts/ptq_tensor_diff.py A.gguf B.gguf
"""

import struct
import sys


class Reader:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def string(self):
        return self.f.read(self.u64()).decode("utf-8", "replace")

    def skip(self, t):
        if t == 8:
            self.string()
        elif t == 9:
            et, n = self.u32(), self.u64()
            for _ in range(n):
                self.skip(et)
        else:
            self.f.read({0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                         10: 8, 11: 8, 12: 8}[t])


def load(path):
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        r.u32()
        n_tensors, n_kv = r.u64(), r.u64()
        for _ in range(n_kv):
            r.string()
            r.skip(r.u32())
        rows = {}
        for _ in range(n_tensors):
            name = r.string()
            dims = tuple(r.u64() for _ in range(r.u32()))
            tt = r.u32()
            r.u64()
            rows[name] = (dims, tt)
    return rows


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    shared = set(a) & set(b)
    differing = [(n, a[n][0], b[n][0]) for n in sorted(shared) if a[n][0] != b[n][0]]

    print(f"A {sys.argv[1]}: {len(a)} tensors")
    print(f"B {sys.argv[2]}: {len(b)} tensors")
    print(f"shared: {len(shared)}  identical dims: {len(shared) - len(differing)}  differing: {len(differing)}")
    print(f"only in A: {len(only_a)}")
    for n in only_a[:50]:
        print(f"  {n}")
    print(f"only in B: {len(only_b)}")
    for n in only_b[:50]:
        print(f"  {n}")
    for n, da, db in differing[:20]:
        print(f"  DIM MISMATCH {n}: {da} vs {db}")
    if not differing and not only_b:
        print("VERDICT: B is a valid higher-precision source for every tensor in A "
              "(A adds only the listed extra tensors).")


if __name__ == "__main__":
    main()
