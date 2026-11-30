"""Prepare the held-out regime-mixture audit.

The 500K reference-query dump is NOT pure answer generation: serve-500k also
dumps the per-question prompt forwards (33.5 tokens x 20 questions = 670 of
6,549 tokens). The 16K dump has the same 670. So "Sigma_q(answer)" as fitted on
2026-11-30 is ~10% question-prefill queries at 500K (17% at 16K), and the 16K
"answer" audit query (token 800) is itself a prompt token.

This script reconstructs the prefill/decode token ranges from the run log, then
emits

  * skip-ans  = every question-prefill token + a decode stripe (t % 5 == 0).
                The fit uses only generated positions that are not held out.
  * skip-doc  = doc tokens 0..5, the audited document positions.
  * q dirs    for the held-out answer tokens (q.bin layer 5, real 24x128).
  * plan.json with the alpha grid and the audit query list.

The audit itself is scripts/sel-mix-audit.ps1. This script is CPU-only and
does not touch the GPU.

Usage: python scripts/sel-mix-prep.py
"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIT = os.path.join(ROOT, "results", "raw", "sel-fit")
OUT = os.path.join(FIT, "mix2")
ANS_DUMP = os.path.join(FIT, "qdump-500k-c30.bin")
ANS_LOG = os.path.join(FIT, "qdump-500k.log")
DOC_DUMP = os.path.join(FIT, "qdump-128k-l5.bin")
DOC_RAW = os.path.join(ROOT, "results", "raw", "sparse-128k-final", "dump")
STRIPE = 5
ANS_AUDIT = [1000, 2000, 3000, 4000, 5000]
DOC_AUDIT = [0, 1, 2, 3, 4, 5]


def n_tokens(path):
    b = open(path, "rb").read(24)
    assert b[:8] == b"QDMP1\0\0\0", path
    return struct.unpack_from("<I", b, 20)[0]


def regimes(log_path, n):
    ev = []
    for line in open(log_path, encoding="utf-8", errors="replace"):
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
    return reg, pos


def main():
    n = n_tokens(ANS_DUMP)
    reg, pos = regimes(ANS_LOG, n)
    pre = sorted(t for t, k in reg.items() if k == "p")
    dec = sorted(t for t, k in reg.items() if k == "a")
    stripe = set(t for t in dec if t % STRIPE == 0)
    skip_ans = sorted(set(pre) | stripe)
    skip_doc = list(DOC_AUDIT)

    for t in ANS_AUDIT:
        if reg.get(t) != "a" or t not in skip_ans:
            sys.exit(f"answer audit token {t} is not a held-out decode token")
    for t in DOC_AUDIT:
        if t not in skip_doc:
            sys.exit(f"doc audit token {t} not held out")

    os.makedirs(OUT, exist_ok=True)
    qroot = os.path.join(OUT, "q")
    os.makedirs(qroot, exist_ok=True)
    bias = os.path.join(DOC_RAW, "bias.bin")
    if not os.path.exists(bias):
        sys.exit(f"missing {bias}")
    for t in ANS_AUDIT:
        d = os.path.join(qroot, f"ans-t{t}")
        os.makedirs(d, exist_ok=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "qdump-token.py"),
                        ANS_DUMP, "5", str(t), os.path.join(d, "q.bin")], check=True)
        shutil.copyfile(bias, os.path.join(d, "bias.bin"))

    open(os.path.join(OUT, "skip-ans.txt"), "w").write(",".join(map(str, skip_ans)))
    open(os.path.join(OUT, "skip-doc.txt"), "w").write(",".join(map(str, skip_doc)))
    plan = {
        "answer_dump": ANS_DUMP,
        "doc_dump": DOC_DUMP,
        "doc_dump_dir": DOC_RAW,
        "dump_tokens": n,
        "log_end": pos,
        "prefill_tokens": len(pre),
        "decode_tokens": len(dec),
        "stripe": STRIPE,
        "fit_decode_tokens": len(dec) - len(stripe),
        "skip_ans_count": len(skip_ans),
        "skip_doc_count": len(skip_doc),
        "alphas": [round(i / 10.0, 1) for i in range(11)],
        "ans_audit": ANS_AUDIT,
        "doc_audit": DOC_AUDIT,
        "frac": 0.055,
    }
    json.dump(plan, open(os.path.join(OUT, "plan.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in plan.items() if not k.endswith("_dump")}, indent=1))


if __name__ == "__main__":
    main()
