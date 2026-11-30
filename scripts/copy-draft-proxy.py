"""Estimate prompt-lookup (copy) draft acceptance on real answers.

Speculative decoding amortises the weight read across m verified tokens: at
500K the dense/loop term is 11.94 ms/token of VRAM traffic and attention is
~26 ms, so a draft that is accepted for A tokens turns one weight pass into
A+1 tokens. The draft must be cheap and exactness comes from verification, so
the only question here is acceptance.

This is a WORD-LEVEL proxy, not the tokenizer. It upper-bounds nothing and
lower-bounds nothing; it is a signal. Rule: a draft is worth prototyping only
if the mean accepted run is >=0.8 (speedup >=1.8x) on extraction answers.

    python scripts/copy-draft-proxy.py
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "fixtures" / "prompt-500k.txt"
K = 3          # history words used to look up a continuation
DRAFT = 4      # words proposed per step


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def parse_answers(path: Path) -> list[tuple[str, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    out = []
    parts = re.split(r"^## (\S+) [-—] ", text, flags=re.M)
    for i in range(1, len(parts), 2):
        qid = parts[i]
        body = parts[i + 1]
        m = re.search(r"```\n(.*?)```", body, flags=re.S)
        if m:
            out.append((qid, m.group(1)))
    return out


def build_index(toks: list[str]):
    idx = defaultdict(list)
    for i in range(len(toks) - K):
        idx[tuple(toks[i:i + K])].append(i)
    return idx


def simulate(answer: list[str], prompt: list[str], idx) -> tuple[int, int, int]:
    """Return (accepted_words, steps, drafted_words) under a 4-word draft."""
    hist = answer[:K]
    pos = K
    acc = steps = drafted = 0
    while pos < len(answer):
        key = tuple(hist[-K:])
        cand = idx.get(key)
        if not cand:
            # no draft: target emits one token
            hist.append(answer[pos]); pos += 1; steps += 1
            continue
        # nearest occurrence to the end (the document's tail is the context)
        start = cand[-1]
        prop = prompt[start + K:start + K + DRAFT]
        drafted += len(prop)
        run = 0
        while run < len(prop) and pos + run < len(answer) and prop[run] == answer[pos + run]:
            run += 1
        acc += run
        # target emits the first non-accepted token (or the next if all accepted)
        take = run + 1
        for w in answer[pos:pos + take]:
            hist.append(w)
        pos += take
        steps += 1
    return acc, steps, drafted


def main() -> None:
    if not PROMPT.exists():
        sys.exit(f"missing {PROMPT}")
    ptoks = words(PROMPT.read_text(encoding="utf-8", errors="replace"))
    idx = build_index(ptoks)
    transcripts = [
        ROOT / "results" / "raw" / "token-bank51-verify.txt",
        ROOT / "results" / "raw" / "sel-gpu" / "qa-16k-dense.txt",
    ]
    for tp in transcripts:
        if not tp.exists():
            continue
        rows = parse_answers(tp)
        if not rows:
            continue
        print(f"\n== {tp.name} ==")
        total_acc = total_steps = 0
        for qid, ans in rows:
            atoks = words(ans)
            if len(atoks) <= K:
                continue
            acc, steps, drafted = simulate(atoks, ptoks, idx)
            total_acc += acc
            total_steps += steps
            rate = acc / max(1, steps)
            print(f"  {qid:10s} words {len(atoks):4d} steps {steps:4d} accepted {acc:4d} "
                  f"({acc / max(1, len(atoks)):.0%} of answer) mean_run {rate:.2f}")
        if total_steps:
            print(f"  TOTAL mean accepted run {total_acc / total_steps:.2f} -> "
                  f"projected speedup {1 + total_acc / total_steps:.2f}x [proxy]")


if __name__ == "__main__":
    main()
