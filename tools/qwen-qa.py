"""Score a model on the 16K slice of the War-and-Peace QA set.

Runs the 10 questions from fixtures/qa-gt16k.json against a llama-server, using a
fixed prompt format for every model so scores are comparable across quants:

    <16K-token prefix of fixtures/prompt-500k.txt>

    Question: <question>
    Answer: <generated>

The server caches the shared prefix (cache_prompt), so only the first request pays
the ~16K prefill.

Usage:
    python tools/qwen-qa.py --tag q1_0 --out results/raw/qwen/qa-q1_0.tsv
Then:
    python scripts/qa-groundtruth.py --fixture fixtures/qa-gt16k.json \
        --answers results/raw/qwen/qa-q1_0.tsv --json
"""
import argparse, json, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPT = ROOT / "fixtures" / "prompt-500k.txt"
FIXTURE = ROOT / "fixtures" / "qa-gt16k.json"
PREFIX_TOKENS = 16384
CHARS_PER_TOKEN = 3.816   # 1_907_817 chars / 499_995 tokens, measured from the fixture


def post(url, payload, timeout=3600):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--server", default="http://127.0.0.1:8099")
    ap.add_argument("--tokens", type=int, default=PREFIX_TOKENS,
                    help="document tokens to read from the fixture prompt")
    ap.add_argument("--pad-tokens", type=int, default=0,
                    help="filler tokens to surround the document with (half before, half after). "
                         "Use ~230000 to test retrieval at a 250K window depth.")
    ap.add_argument("--n-predict", type=int, default=256,
                    help="token budget per answer. 96 is too small: this is a reasoning model "
                         "and the scratchpad eats the budget, so answers come back EMPTY and the "
                         "score reads low (measured: pruned208 8/10 at 96 vs 9/10 at 256).")
    args = ap.parse_args()

    out = Path(args.out) if args.out else ROOT / f"results/raw/qwen/qa-{args.tag}.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)

    text = PROMPT.read_text(encoding="utf-8", errors="replace")
    prefix = text[: int(args.tokens * CHARS_PER_TOKEN)]
    if args.pad_tokens > 0:
        # Bury the document in the middle of a long context: half the filler before it, half
        # after. That is the case the QSA indexer has to get right - the answer passages sit
        # ~half the window away from the question.
        filler_chars = int(args.pad_tokens * CHARS_PER_TOKEN)
        unit = ("The quick brown fox jumps over the lazy dog and keeps running through the "
                "meadow while the river carries the season downstream. ")
        half = (unit * (filler_chars // 2 // len(unit)))
        prefix = half + prefix + half
        print(f"depth test: document at ~{len(half)/CHARS_PER_TOKEN:,.0f} tokens of filler "
              f"either side, total ~{len(prefix)/CHARS_PER_TOKEN:,.0f} tokens", file=sys.stderr)
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    # health check
    try:
        with urllib.request.urlopen(args.server + "/health", timeout=10) as r:
            assert json.loads(r.read())["status"] == "ok"
    except Exception as e:
        print(f"server not ready: {e}", file=sys.stderr)
        return 2

    rows = []
    for i, q in enumerate(fixture["questions"], 1):
        # Use the model's own chat template. A raw "Question:/Answer:" completion prompt
        # on top of a 16K novel prefix made the model continue the novel and echo the
        # question back; that measured the harness, not the model (0/10 on both).
        messages = [
            {"role": "system", "content":
                "You answer questions about the document the user provides. "
                "Reply with only the shortest exact answer, no explanation, no preamble."},
            {"role": "user", "content":
                f"Document:\n{prefix}\n\nQuestion: {q['question']}\nShortest exact answer:"},
        ]
        t0 = time.time()
        try:
            res = post(args.server + "/v1/chat/completions", {
                "messages": messages,
                "n_predict": args.n_predict,
                "temperature": 0.0,
                "cache_prompt": True,
            })
            answer = ((res.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            answer = " ".join(answer.strip().replace("\t", " ").split())
            tps = res.get("timings", {}).get("predicted_per_second", 0)
            print(f"[{i}/{len(fixture['questions'])}] {q['id']} {time.time()-t0:6.1f}s "
                  f"{tps:5.1f} tok/s | {answer[:90]}", flush=True)
        except Exception as e:
            answer = ""
            print(f"[{i}/{len(fixture['questions'])}] {q['id']} FAILED: {e}", file=sys.stderr, flush=True)
        rows.append((q["id"], answer))

    out.write_text("id\tanswer\n" + "\n".join(f"{i}\t{a}" for i, a in rows) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
