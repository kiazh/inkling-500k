"""Reconstruct the per-token regime of a serve-500k QDMP1 dump.

serve-500k dumps the query of every forward, including the per-question prompt
prefill, so a dump labelled "answer" is a blend. The run log prints
"question prefill N tok" and "answer M tok" per question in execution order;
that is enough to label each dumped token as prompt ('p') or generated ('a').

Usage: python scripts/qdump-regimes.py <dump.bin> <run.log> <out-prefix>
Writes <out-prefix>.prefill.txt and <out-prefix>.decode.txt (comma lists) and
prints the counts. CPU only.
"""
import re
import struct
import sys


def main():
    dump, log, out = sys.argv[1], sys.argv[2], sys.argv[3]
    b = open(dump, "rb").read(24)
    assert b[:8] == b"QDMP1\0\0\0", dump
    n = struct.unpack_from("<I", b, 20)[0]
    ev = []
    for line in open(log, encoding="utf-8", errors="replace"):
        m = re.search(r"question prefill (\d+) tok", line)
        if m:
            ev.append(("p", int(m.group(1))))
        m = re.search(r"answer (\d+) tok \((\d+) decode", line)
        if m:
            ev.append(("a", int(m.group(1))))
    pos = 0
    reg = {}
    for kind, count in ev:
        for t in range(pos, min(pos + count, n)):
            reg[t] = kind
        pos += count
    pre = [t for t in range(n) if reg.get(t) == "p"]
    dec = [t for t in range(n) if reg.get(t) == "a"]
    open(out + ".prefill.txt", "w").write(",".join(map(str, pre)))
    open(out + ".decode.txt", "w").write(",".join(map(str, dec)))
    print(f"{dump}: {n} tokens, {len(pre)} prompt, {len(dec)} generated, "
          f"log events end at {pos}, unlabelled {n - len(pre) - len(dec)}")


if __name__ == "__main__":
    main()
