#!/usr/bin/env python3
"""Run a short cold-decode screen against llama-server.

Each run starts a fresh server with the requested flags, applies the chat
template to fixtures/prompt-4k.txt, sends one non-cached completion, and
records the server-reported timings plus per-token latencies.

Values are measured, never inferred. A run that fails to become healthy or
returns no timings is recorded as failed and excluded from the ranking.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def post_json(url: str, payload: dict, timeout: float = 300.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def wait_health(port: int, proc: subprocess.Popen, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                body = json.loads(r.read())
            if body.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def pct(values: list[float], q: float):
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return round(values[idx], 2)


def run_one(cfg: dict, base: dict, prompt: str, n_predict: int, port: int,
            out_dir: Path, server: Path, model: Path) -> dict:
    tag = cfg["tag"]
    log_dir = out_dir / tag
    log_dir.mkdir(parents=True, exist_ok=True)

    ctx = cfg.get("ctx", base["ctx"])
    ubatch = cfg.get("ubatch", base["ubatch"])
    threads = cfg.get("threads", base["threads"])
    n_cpu_moe = cfg.get("n_cpu_moe", base["n_cpu_moe"])
    ctk = cfg.get("ctk", "q4_0")
    ctv = cfg.get("ctv", "q4_0")
    moe_cache = cfg.get("moe_cache_mib", base["moe_cache_mib"])
    gfx = str(cfg.get("graphics_queue", base["graphics_queue"]))

    args = [
        str(server), "-m", str(model),
        "-c", str(ctx), "-ngl", "99", "-fa", "on",
        "-ctk", ctk, "-ctv", ctv,
        "-b", str(base["batch"]), "-ub", str(ubatch),
        "--no-context-shift", "--jinja", "--metrics", "--slots",
        "--ctx-checkpoints", "0", "-np", "1",
        "-t", str(threads), "-tb", str(threads),
        "-lv", "4",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    if cfg.get("cmoe"):
        args.append("-cmoe")
    else:
        args += ["--n-cpu-moe", str(n_cpu_moe)]
    if moe_cache:
        args += ["--moe-cache-mib", str(moe_cache)]
    if cfg.get("moe_cache_cpu_share") is not None:
        args += ["--moe-cache-cpu-share", str(cfg["moe_cache_cpu_share"])]
    if cfg.get("no_mmap"):
        args.append("--no-mmap")
    for extra in cfg.get("extra_args", []):
        args.append(str(extra))

    env = os.environ.copy()
    env["GGML_VK_ALLOW_GRAPHICS_QUEUE"] = gfx

    stdout = open(log_dir / "stdout.log", "w", encoding="utf-8", errors="replace")
    stderr = open(log_dir / "stderr.log", "w", encoding="utf-8", errors="replace")
    started = time.time()
    proc = subprocess.Popen(args, stdout=stdout, stderr=stderr, env=env)
    result = {"tag": tag, "argv": args[1:], "graphics_queue": gfx, "ok": False}
    try:
        if not wait_health(port, proc, 240):
            result["error"] = "server did not become healthy"
            return result
        result["load_s"] = round(time.time() - started, 2)

        tpl = post_json(
            f"http://127.0.0.1:{port}/apply-template",
            {"messages": [{"role": "user", "content": prompt}]},
        )
        tok = post_json(
            f"http://127.0.0.1:{port}/tokenize",
            {"content": tpl["prompt"], "add_special": False, "parse_special": True},
        )
        result["prompt_n"] = len(tok["tokens"])

        body = {
            "prompt": tpl["prompt"], "n_predict": n_predict,
            "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
            "seed": 42, "stream": True, "cache_prompt": False,
            "timings_per_token": True, "ignore_eos": True,
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion", data=data,
            headers={"Content-Type": "application/json"},
        )
        marks: dict[int, float] = {}
        final = None
        req_start = time.time()
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                try:
                    obj = json.loads(line[6:])
                except Exception:
                    continue
                if obj.get("stop") or ("timings" in obj and obj.get("stop")):
                    final = obj
                tim = obj.get("timings") or {}
                n = tim.get("predicted_n") or 0
                if n > 0:
                    marks[n] = tim.get("predicted_ms") or 0.0
                    final = obj

        if final is None:
            result["error"] = "no completion timings"
            return result
        tim = final.get("timings") or {}
        result["request_s"] = round(time.time() - req_start, 2)
        result["cache_n"] = tim.get("cache_n")
        result["prompt_ms"] = tim.get("prompt_ms")
        result["prompt_tok_s"] = round(tim.get("prompt_per_second") or 0.0, 2)
        result["predicted_n"] = tim.get("predicted_n")
        result["predicted_ms"] = tim.get("predicted_ms")
        result["decode_tok_s"] = round(tim.get("predicted_per_second") or 0.0, 2)

        ordered = sorted(marks.items())
        deltas = [round(ordered[i][1] - ordered[i - 1][1], 2) for i in range(1, len(ordered))]
        # Steady state: drop the first 32 tokens (cache/first-touch effects).
        steady = [d for d in deltas[32:] if d > 0]
        result["p50_ms"] = pct(deltas, 0.50)
        result["p95_ms"] = pct(deltas, 0.95)
        result["steady_tok_s"] = round(1000.0 / statistics.mean(steady), 2) if steady else None
        result["ok"] = True
        return result
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        stdout.close()
        stderr.close()
        time.sleep(3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "decode-screen.json"))
    ap.add_argument("--prompt", default=str(ROOT / "fixtures" / "prompt-4k.txt"))
    ap.add_argument("--out", default=str(ROOT / "results" / "raw" / "decode-screen"))
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--server", default="", help="override llama-server.exe path")
    ap.add_argument("--only", nargs="*", help="run only these tags")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = Path(args.prompt).read_text(encoding="utf-8")
    server = Path(args.server) if args.server else ROOT / "build" / "b12810-vulkan" / "llama-server.exe"
    model = ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"

    runs = cfg["runs"]
    if args.only:
        runs = [r for r in runs if r["tag"] in args.only]

    results = []
    for i, run in enumerate(runs, 1):
        print(f"[{i}/{len(runs)}] {run['tag']}", flush=True)
        res = run_one(run, cfg["base"], prompt, args.n_predict, args.port, out_dir, server, model)
        results.append(res)
        print(json.dumps(res), flush=True)
        (out_dir / f"{run['tag']}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    (out_dir / "screen.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    ok = [r for r in results if r.get("ok")]
    ok.sort(key=lambda r: r["decode_tok_s"], reverse=True)
    lines = ["| tag | n_cpu_moe | decode tok/s | steady tok/s | p50 ms | p95 ms | prefill tok/s | adapter note |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in ok:
        lines.append(
            f"| {r['tag']} | {r['argv'][r['argv'].index('--n-cpu-moe') + 1] if '--n-cpu-moe' in r['argv'] else 'cmoe'} | "
            f"{r['decode_tok_s']} | {r.get('steady_tok_s')} | {r['p50_ms']} | {r['p95_ms']} | "
            f"{r['prompt_tok_s']} | |"
        )
    table = "\n".join(lines)
    (out_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
