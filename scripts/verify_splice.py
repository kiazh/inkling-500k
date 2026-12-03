"""Verify that a spliced GGUF kept the declared tensors byte-identical to the original.

Usage: python scripts/verify_splice.py orig.gguf new.gguf name1 name2 ...
Prints sha256 of each tensor payload in both files and PASS/FAIL.
"""

import hashlib
import struct
import sys


def load(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        struct.unpack("<I", f.read(4))[0]
        nt = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]
        for _ in range(nkv):
            n = struct.unpack("<Q", f.read(8))[0]
            f.read(n)
            t = struct.unpack("<I", f.read(4))[0]
            if t == 8:
                m = struct.unpack("<Q", f.read(8))[0]
                f.read(m)
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                if et == 8:
                    for _ in range(cnt):
                        m = struct.unpack("<Q", f.read(8))[0]
                        f.read(m)
                else:
                    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                            10: 8, 11: 8, 12: 8}[et]
                    f.read(size * cnt)
            else:
                f.read({0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                        10: 8, 11: 8, 12: 8}[t])
        infos = {}
        for _ in range(nt):
            n = struct.unpack("<Q", f.read(8))[0]
            name = f.read(n).decode()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            tt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            infos[name] = (dims, tt, off)
        end = f.tell()
    align = 32
    data_off = (end + align - 1) // align * align
    return infos, data_off


SIZES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144),
         13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98),
         19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
         29: (256, 56), 30: (1, 2), 40: (64, 36), 42: (64, 18)}


def nbytes(dims, tt):
    n = 1
    for d in dims:
        n *= d
    w, b = SIZES[tt]
    return n // w * b


def sha(path, off, size):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(off)
        left = size
        while left:
            b = f.read(min(1 << 20, left))
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def main():
    a, aoff = load(sys.argv[1])
    b, boff = load(sys.argv[2])
    ok = bad = 0
    for name in sys.argv[3:]:
        if name not in a or name not in b:
            print(f"MISSING {name}")
            bad += 1
            continue
        da, ta, oa = a[name]
        db, tb, ob = b[name]
        sa, sb = nbytes(da, ta), nbytes(db, tb)
        ha = sha(sys.argv[1], aoff + oa, sa)
        hb = sha(sys.argv[2], boff + ob, sb)
        same_type = ta == tb
        print(f"{'PASS' if ha == hb and same_type else 'FAIL'} {name:40s} "
              f"type {ta}->{tb} size {sa}->{sb} {ha[:12]} {hb[:12]}")
        if ha == hb and same_type:
            ok += 1
        else:
            bad += 1
    print(f"\n{ok} identical, {bad} different")


if __name__ == "__main__":
    main()
