"""Does the answer-regime Sigma_q depend on the decode position?

The 500K reference dump is 20 questions x up to 320 decode tokens.  The
selector sees the token position at decode time (`q0 - doc_len`), so a metric
conditioned on that position is legal and costs nothing.  This script maps
every dumped token to (question, position) from qdump-500k.log, then compares
the whitening mismatch of a global answer metric against metrics fitted on a
position window around each audited token.

Pure CPU; no GPU.
"""
import importlib.util
import re

import numpy as np

spec = importlib.util.spec_from_file_location("smf", "scripts/sel-mixture-fit.py")
smf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smf)

LOG = "results/raw/sel-fit/qdump-500k.log"
DUMP = "results/raw/sel-fit/qdump-500k-c30.bin"
LAYER = 5


def positions():
    """Return a list of (question, pos) for every dump token, in dump order."""
    lens = []
    for line in open(LOG, encoding="utf-8", errors="replace"):
        m = re.search(r"answer (\d+) tok", line)
        if m:
            lens.append(int(m.group(1)))
    if not lens:
        raise SystemExit("no answer lengths in the log")
    out = []
    for qi, n in enumerate(lens):
        for p in range(n):
            out.append((qi, p))
    return out, lens


def sigma_for_tokens(dump, layer, keep):
    slots = [i for i, l in enumerate(dump["layers"]) if l == layer]
    arr = dump["arr"]
    x = arr[np.ix_(np.array(keep, dtype=np.int64), slots)]
    S = np.empty((8, 128, 128), dtype=np.float64)
    for kv in range(8):
        q = x[:, :, kv * 3:(kv + 1) * 3, :].reshape(-1, 128).astype(np.float64)
        S[kv] = (q.T @ q) / len(q)
    return S


def main():
    dump = smf.load(DUMP)
    pos, lens = positions()
    print(f"{len(lens)} answers, {len(pos)} dumped tokens; dump has {dump['n_tok']}")
    assert len(pos) == dump["n_tok"], "question-length mapping does not match the dump"
    audit = [1500, 3000, 4000]
    for t in audit:
        qi, p = pos[t]
        print(f"token {t}: question {qi+1}, position {p}")

    # Global metric, excluding the three audit tokens.
    base = sigma_for_tokens(dump, LAYER, [t for t in range(dump["n_tok"]) if t not in audit])
    print("\nglobal answer metric (audit tokens excluded):")
    for t in audit:
        qi, p = pos[t]
        q = smf.held_out_queries(dump, LAYER, [t])[t]
        vals = [smf.mismatch(base[kv], q[kv]).mean() for kv in range(8)]
        print(f"  token {t} (pos {p}): proxy mean {np.mean(vals):.1f}")

    # Position windows around each audit token, excluding the audit tokens.
    print("\nposition-window metric (all questions, |pos-p0|<=W, audit tokens excluded):")
    for W in (20, 40, 80, 160):
        print(f"  W={W}")
        for t in audit:
            qi, p = pos[t]
            keep = [u for u in range(dump["n_tok"])
                    if u not in audit and abs(pos[u][1] - p) <= W]
            if len(keep) < 256:
                print(f"    token {t} pos {p}: only {len(keep)} rows, skipped")
                continue
            S = sigma_for_tokens(dump, LAYER, keep)
            q = smf.held_out_queries(dump, LAYER, [t])[t]
            vals = [smf.mismatch(S[kv], q[kv]).mean() for kv in range(8)]
            print(f"    token {t} pos {p}: rows {len(keep)*3}, proxy mean {np.mean(vals):.1f}")

    # Same-question metric: does the question identity matter more than position?
    print("\nsame-question metric (audit token and its question excluded):")
    for t in audit:
        qi, p = pos[t]
        keep = [u for u in range(dump["n_tok"]) if u not in audit and pos[u][0] != qi]
        S = sigma_for_tokens(dump, LAYER, keep)
        q = smf.held_out_queries(dump, LAYER, [t])[t]
        vals = [smf.mismatch(S[kv], q[kv]).mean() for kv in range(8)]
        print(f"  token {t} q{qi+1}: rows {len(keep)*3}, proxy mean {np.mean(vals):.1f}")


if __name__ == "__main__":
    main()
