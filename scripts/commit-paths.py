"""Commit a fixed list of paths without touching the shared index.

Concurrent sessions stage and commit in this working tree; using the real index
would sweep their files into this commit. Build the tree in a temporary index
from HEAD plus exactly these blobs instead.
"""
import os
import subprocess
import sys
import tempfile

PATHS = [
    "docs/autonomous-log.md",
    "scripts/qa-groundtruth.py",
    "scripts/step0-diff.py",
    "scripts/visit-diff.py",
    "rust-engine/src/bin/qa-ids.rs",
    "rust-engine/src/bin/serve-500k.rs",
    "rust-engine/src/bin/prefill-chain.rs",
    "results/raw/prefill-chain/run-q16d1.txt",
    "results/raw/prefill-chain/run-unb16d1.txt",
    "results/ref-logits/prompt-16k.ids",
    "results/ref-logits/prompt-16kq1.ids",
    "results/ref-logits/prompt-16kq-serve.ids",
    "results/ref-logits/prompt-16kf-docpre.ids",
    "results/ref-logits/prompt-16kf.ids",
    "results/ref-logits/prompt-16k-llama.ids",
    "results/ref-logits/prompt-16k-render2.ids",
    "results/ref-logits/doc-60000.txt",
]
for model in ("qa16k-d1", "qa16k-unb-d1"):
    for b in (0, 32, 96):
        base = f"results/raw/serve-500k/{model}-b{b}"
        PATHS += [f"{base}.txt", f"{base}.jsonl", f"{base}-serve.txt", f"{base}-score.txt"]

MSG = sys.argv[1] if len(sys.argv) > 1 else "serve: D1 16K re-score (base 10/10 at budget 32) + instrumentation"
PATHS = [p for p in PATHS if os.path.exists(p)]


def git(*args, env=None):
    r = subprocess.run(["git", *args], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout.strip()


head = git("rev-parse", "HEAD")
branch = git("symbolic-ref", "--short", "HEAD")
idx = os.path.join(tempfile.gettempdir(), "idx_mycommit")
if os.path.exists(idx):
    os.remove(idx)
env = dict(os.environ, GIT_INDEX_FILE=idx)
git("read-tree", head, env=env)
for p in PATHS:
    blob = git("hash-object", "-w", p)
    git("update-index", "--add", "--cacheinfo", f"100644,{blob},{p}", env=env)
tree = git("write-tree", env=env)
commit = git("commit-tree", tree, "-p", head, "-m", MSG)
git("update-ref", f"refs/heads/{branch}", commit, head)
print(f"{len(PATHS)} paths -> {commit}")
for p in PATHS:
    print(" ", p)
