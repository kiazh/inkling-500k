"""Build the 192K Attention Matching prompt: the exact 128K document used by
results/raw/sparse-128k-final, followed by a continuation that is only there to
manufacture reference queries.

doc A is copied byte-for-byte from fixtures/needle-128k.txt, so with the same chat
template the first 129,434 tokens (and therefore the first 129,434 KV rows) are
identical to the 128K run. doc B is a slice of War and Peace from a region the
128K fixture does not cover (it ends at char 489,469 of the same book).

    python scripts/attn-match-prompt.py [--chars 250000]
"""
import argparse
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=int, default=250_000, help="size of doc B in characters")
    ap.add_argument("--from-char", type=int, default=520_000, help="start of doc B in prompt-256k.txt")
    ap.add_argument("--out", default="fixtures/attn-match-192k.txt")
    args = ap.parse_args()

    a = (ROOT / "fixtures" / "needle-128k.txt").read_text(encoding="utf-8")
    book = (ROOT / "fixtures" / "prompt-256k.txt").read_text(encoding="utf-8")
    assert len(a) == 489_469, len(a)

    start = args.from_char
    nl = book.find("\n\n", start)
    if nl > 0:
        start = nl + 2
    end = start + args.chars
    nl = book.rfind("\n\n", start, end)
    if nl > 0:
        end = nl
    b = book[start:end]
    assert len(b) > 200_000, len(b)

    out = ROOT / args.out
    out.write_text(a + "\n\n" + b + "\n", encoding="utf-8")
    print(f"docA_chars={len(a)} docB_chars={len(b)} total_chars={len(a) + 2 + len(b) + 1} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
