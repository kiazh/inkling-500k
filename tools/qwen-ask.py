"""Ask Qwen4 a question about a whole project, using the 250K window.

Packs a directory (or a single file) into one prompt, sends it to the local llama-server,
and prints the answer. Files are included in path order until the token budget is reached;
anything skipped is listed so you know what the model did not see.

Examples:
    python tools/qwen-ask.py --path . --question "Where is the KV cache allocated?"
    python tools/qwen-ask.py --path src --question "List the public entry points" --max-tokens 150000
    python tools/qwen-ask.py --path README.md --question "Summarise this"

Notes:
  * 3.8 chars/token is the measured ratio for this tokenizer on prose/code.
  * The prompt is a single document, so the model reasons over real file contents rather
    than retrieval. Keep the budget under the server's -c (262144) minus output room.
  * Send `enable_thinking: false` for a direct answer; leave it on for harder analysis.
"""
import argparse, json, os, sys, time, urllib.request
from pathlib import Path

# dirs that are noise for a code question
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "target", "build",
             "dist", ".idea", ".vs", "models", "results", ".pytest_cache", ".mypy_cache"}
SKIP_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz", ".7z",
            ".exe", ".dll", ".so", ".dylib", ".bin", ".gguf", ".safetensors", ".pyc",
            ".mp4", ".mp3", ".wav", ".pt", ".onnx", ".o", ".a", ".obj", ".pdb"}
CHARS_PER_TOKEN = 3.8


def collect(root: Path, include: list[str] | None, max_chars: int):
    """Return (packed_text, included[(path, chars)], skipped[(path, reason)])."""
    files: list[Path] = []
    if root.is_file():
        files = [root]
    else:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                p = Path(dirpath) / fn
                if p.suffix.lower() in SKIP_EXT:
                    continue
                if include and not any(p.match(g) for g in include):
                    continue
                files.append(p)
    files.sort(key=lambda p: str(p).lower())

    packed, included, skipped = [], [], []
    used = 0
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="strict")
        except (UnicodeDecodeError, OSError):
            skipped.append((str(p), "binary or unreadable"))
            continue
        block = f"\n=== FILE: {p} ===\n{text}\n"
        if used + len(block) > max_chars:
            skipped.append((str(p), "over budget"))
            continue
        packed.append(block)
        included.append((str(p), len(block)))
        used += len(block)
    return "".join(packed), included, skipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, help="file or directory to send")
    ap.add_argument("--question", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:8099")
    ap.add_argument("--max-tokens", type=int, default=30000,
                    help="context budget. KEEP THIS SMALL for interactive use: prefill runs "
                         "at ~338 tok/s under 74K but ~65 tok/s above 82K, so a 5K pack is ~17s "
                         "while a 180K pack is ~45 min. Raise only for real whole-repo questions.")
    ap.add_argument("--n-predict", type=int, default=1024)
    ap.add_argument("--include", nargs="*", default=None,
                    help="glob patterns, e.g. '*.py' '*.rs' '*.md'")
    ap.add_argument("--thinking", action="store_true", help="leave reasoning on")
    ap.add_argument("--out", default=None, help="write the answer to this file")
    args = ap.parse_args()

    root = Path(args.path).resolve()
    if not root.exists():
        print(f"path not found: {root}", file=sys.stderr)
        return 2

    max_chars = int(args.max_tokens * CHARS_PER_TOKEN)
    body_text, included, skipped = collect(root, args.include, max_chars)
    if not included:
        print("nothing to send (all files skipped)", file=sys.stderr)
        return 2

    approx_tokens = len(body_text) / CHARS_PER_TOKEN
    print(f"packing {len(included)} files, ~{approx_tokens:,.0f} tokens", file=sys.stderr)
    if skipped:
        print(f"skipped {len(skipped)} files (not seen by the model):", file=sys.stderr)
        for p, why in skipped[:10]:
            print(f"  - {p} ({why})", file=sys.stderr)
        if len(skipped) > 10:
            print(f"  ... and {len(skipped)-10} more", file=sys.stderr)

    messages = [
        {"role": "system", "content": "You answer questions about the code project provided. "
                                      "Cite file paths and be concrete. If something is not in "
                                      "the provided files, say so rather than guessing."},
        {"role": "user", "content": f"{body_text}\n\nQuestion: {args.question}"},
    ]
    payload = {"messages": messages, "n_predict": args.n_predict, "temperature": 0.2}
    if not args.thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    req = urllib.request.Request(args.server + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            res = json.loads(r.read().decode())
    except Exception as e:
        print(f"request failed: {e}", file=sys.stderr)
        return 3

    msg = (res.get("choices") or [{}])[0].get("message") or {}
    answer = msg.get("content") or ""
    t = res.get("timings", {})
    print(answer)
    print(f"\n--- prompt {t.get('prompt_n')} tok @ {t.get('prompt_per_second', 0):.1f} t/s, "
          f"answer {t.get('predicted_n')} tok @ {t.get('predicted_per_second', 0):.1f} t/s, "
          f"wall {time.time()-t0:.1f}s", file=sys.stderr)

    if args.out:
        Path(args.out).write_text(answer, encoding="utf-8")
        print(f"answer written to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
