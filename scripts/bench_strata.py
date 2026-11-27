#!/usr/bin/env python3
"""Cold 500K benchmark against the Strata OpenAI-compatible server.

Sends one chat completion with cache reuse disabled where the API allows it,
streams the response, and records TTFT, generated tokens, decode time and
decode tok/s from the stream. Raw SSE and a JSON summary are kept.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get_json(url: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--prompt", default=str(ROOT / "fixtures" / "prompt-500k.txt"))
    ap.add_argument("--model", default="")
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--out", default=str(ROOT / "results" / "raw" / "strata-500k"))
    ap.add_argument("--timeout", type=float, default=7200.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    models = get_json(args.url + "/v1/models")
    data = models.get("data") or []
    model = args.model or (data[0]["id"] if data else "inkling-2-mini")
    prompt = Path(args.prompt).read_text(encoding="utf-8")

    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.n_predict,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        args.url + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )

    content: list[str] = []
    chunk_times: list[float] = []
    usage = None
    finish = None
    started = time.time()
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        with (out / "sse.jsonl").open("w", encoding="utf-8") as raw:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                if line.startswith("data: "):
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except Exception:
                        continue
                    now = time.time() - started
                    raw.write(json.dumps({"t": round(now, 3), "event": obj}, ensure_ascii=False) + "\n")
                    if obj.get("usage"):
                        usage = obj["usage"]
                    for choice in obj.get("choices") or []:
                        delta = choice.get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            content.append(piece)
                            chunk_times.append(now)
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]

    total_s = time.time() - started
    text = "".join(content)
    ttft = chunk_times[0] if chunk_times else None
    decode_s = (chunk_times[-1] - chunk_times[0]) if len(chunk_times) > 1 else 0.0
    n_tokens = (usage or {}).get("completion_tokens") or len(chunk_times)
    decode_tps = (n_tokens - 1) / decode_s if decode_s > 0 and n_tokens > 1 else None

    summary = {
        "model": model,
        "prompt_file": args.prompt,
        "prompt_chars": len(prompt),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "generated_tokens": n_tokens,
        "finish_reason": finish,
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(decode_tps, 2) if decode_tps else None,
        "total_s": round(total_s, 3),
        "usage": usage,
        "output_chars": len(text),
        "output_head": text[:400],
        "output_tail": text[-200:],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "output.txt").write_text(text, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
