"""Offline acceptance oracle for the k=4 copy/n-gram drafter. CPU only.

Three selectors over the exact token history (document + accepted answer prefix):
  recent  - most recent earlier occurrence of the last-n suffix (PLD standard)
  freq    - continuation token with the most votes among all occurrences
  oracle  - longest accepted prefix over all occurrences (cheating ceiling)

Scored against the true greedy continuation, so the number is exact prefix
acceptance for a greedy verify pass.

Usage:
  python scripts/spec-accept.py gate      # 500K doc + the 64-token bank51 answer
  python scripts/spec-accept.py qa        # 500K doc + the 16K QA answer ids
  python scripts/spec-accept.py doc       # the document's own last 20K positions
"""
import json
import struct
import sys
from collections import defaultdict

ROOT = "."


def load_ids(path):
    with open(path, "rb") as f:
        b = f.read()
    return list(struct.unpack("<%dI" % (len(b) // 4), b))


class Finder:
    """ngram -> list of (next_token, position) inserted so far."""

    def __init__(self, ids, n):
        self.ids = ids
        self.n = n
        self.tab = defaultdict(list)
        self.base = 1 << 21
        # seed with every position in the corpus
        for q in range(n, len(ids)):
            self._add(q)

    def key(self, q):
        n = self.n
        k = 0
        for j in range(q - n, q):
            k = k * self.base + self.ids[j]
        return k

    def _add(self, q):
        self.tab[self.key(q)].append((self.ids[q], q))

    def add(self, q):
        self._add(q)

    def draft(self, p, k, mode, truth=None):
        """Draft k tokens starting at position p from occurrences before p."""
        n = self.n
        if p - n < 0:
            return []
        cands = [(t, q) for (t, q) in self.tab.get(self.key(p), ()) if q < p]
        if not cands:
            return []
        if mode == "recent":
            t, q = cands[-1]
            out = [t]
            # follow the same source occurrence forward while it stays < p
            for j in range(1, k):
                if q + j >= p:
                    break
                out.append(self.ids[q + j])
            return out
        if mode == "freq":
            votes = defaultdict(int)
            keep = {}
            for t, q in cands:
                votes[t] += 1
                keep[t] = q
            t = max(votes, key=lambda x: (votes[x], keep[x]))
            q = keep[t]
            out = [t]
            for j in range(1, k):
                if q + j >= p:
                    break
                out.append(self.ids[q + j])
            return out
        if mode == "oracle":
            best = []
            for t, q in cands[-256:]:
                out = []
                for j in range(k):
                    if q + j >= p:
                        break
                    out.append(self.ids[q + j])
                if truth is not None and accept_len(out, truth) > accept_len(best, truth):
                    best = out
            return best
        raise ValueError(mode)


def accept_len(draft, truth):
    a = 0
    for d, t in zip(draft, truth):
        if d != t:
            break
        a += 1
    return a


def run(seq, positions, k, n, modes=("recent", "freq", "oracle"), label=""):
    f = Finder(seq, n)
    res = {m: [] for m in modes}
    fired = {m: 0 for m in modes}
    for p in positions:
        truth = seq[p:p + k]
        for m in modes:
            d = f.draft(p, k, m, truth)
            if d:
                fired[m] += 1
            res[m].append(accept_len(d, truth))
    print(f"{label} n={n} k={k} positions={len(positions)}")
    for m in modes:
        a = res[m]
        mean = sum(a) / len(a)
        acc = sum(1 for x in a if x > 0) / len(a)
        print(f"  {m:6s} fire {fired[m]/len(a)*100:5.1f}%  "
              f"mean accepted {mean:.3f}  P(>=1) {acc*100:5.1f}%  "
              f"tokens/pass {1+mean:.3f}")
    return res


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "gate"
    doc = load_ids(f"{ROOT}/fixtures/prompt-500k.ids")
    if mode == "gate":
        a = json.loads(open(f"{ROOT}/results/raw/serve-500k/run.jsonl").read().strip().splitlines()[0])
        ans = a["answer_ids"]
        seq = doc + ans
        positions = list(range(len(doc), len(doc) + len(ans)))
        for n in (2, 3, 4):
            for k in (2, 4):
                run(seq, positions, k, n, label=f"[gate] doc {len(doc)} + ans {len(ans)}")
    elif mode == "qa":
        import glob
        import re
        ans = []
        for p in sorted(glob.glob(f"{ROOT}/results/raw/serve-500k/qa16k-d1-b*.jsonl")):
            for ln in open(p, encoding="utf-8", errors="replace").read().splitlines():
                k = ln.find('"answer_ids":[')
                if k < 0:
                    continue
                i = k + len('"answer_ids":[')
                ids = []
                cur = ""
                while i < len(ln):
                    c = ln[i]
                    if c.isdigit():
                        cur += c
                    elif c == "," and cur:
                        ids.append(int(cur)); cur = ""
                    elif c == "]" and cur:
                        ids.append(int(cur)); break
                    elif c in ",]}":
                        pass
                    else:
                        break
                    i += 1
                if ids:
                    ans.append(ids)
        print(f"{len(ans)} answers, {sum(len(x) for x in ans)} tokens")
        for n in (2, 3):
            tot = {m: 0 for m in ("recent", "freq", "oracle")}
            passes = 0
            for a in ans:
                seq = doc + a
                positions = list(range(len(doc), len(doc) + len(a)))
                for m in tot:
                    f = Finder(seq, n)
                    for p in positions:
                        truth = seq[p:p + 4]
                        tot[m] += accept_len(f.draft(p, 4, m, truth), truth)
                passes += len(a)
            for m in tot:
                print(f"  [qa] n={n} k=4 {m:6s} tokens/pass {1+tot[m]/passes:.3f}")
    elif mode == "doc":
        start = len(doc) - 20000
        positions = list(range(start, len(doc) - 8))
        for n in (2, 3, 4):
            run(doc, positions, 4, n, label="[doc] last 20K of the 500K prompt")


if __name__ == "__main__":
    main()
