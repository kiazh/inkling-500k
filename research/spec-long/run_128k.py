#!/usr/bin/env python3
"""Drive one llama-server speculative-decoding measurement at 128K.

Starts a server with a fixed config, optionally restores a saved slot KV, sends
one completion over the exact 128K fixture, and records server-reported timings
plus draft acceptance. Supports saving the slot after the run for reuse by
another spec config with the same n_rs_seq.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def post_json(url, payload, timeout=3600.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def post_slot(port, action, filename, timeout=3600.0):
    url = f"http://127.0.0.1:{port}/slots/0?action={action}"
    req = urllib.request.Request(url, data=json.dumps({"filename": filename}).encode("utf-8"),
                                 method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def wait_health(port, proc, timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return round(values[idx], 2)


def parse_stats(log_path: Path) -> dict:
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    out = {}
    m = list(re.finditer(r"draft acceptance =\s*([0-9.]+)\s*\(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([0-9.]+)", text))
    if m:
        g = m[-1]
        out["draft_accept_ratio"] = float(g.group(1))
        out["draft_accepted"] = int(g.group(2))
        out["draft_generated"] = int(g.group(3))
        out["mean_acc_len"] = float(g.group(4))
    m = list(re.finditer(r"acc per pos = \(([^)]*)\)", text))
    if m:
        out["acc_per_pos"] = [float(x) for x in m[-1].group(1).split(",")]
    m = list(re.finditer(r"statistics\s+([\w-]+): #calls\(b,g,a\) =\s*(\d+)\s+(\d+)\s+(\d+), #gen drafts =\s*(\d+), #acc drafts =\s*(\d+), #gen tokens =\s*(\d+), #acc tokens =\s*(\d+), #mean acc len =\s*([0-9.]+), #acc rate/pos = \(([^)]*)\), dur\(b,g,a\) = ([0-9.]+), ([0-9.]+), ([0-9.]+) ms", text))
    if m:
        g = m[-1]
        out["spec_type"] = g.group(1)
        out["spec_calls"] = [int(g.group(i)) for i in (2, 3, 4)]
        out["spec_gen_drafts"] = int(g.group(5))
        out["spec_acc_drafts"] = int(g.group(6))
        out["spec_gen_tokens"] = int(g.group(7))
        out["spec_acc_tokens"] = int(g.group(8))
        out["spec_mean_acc_len"] = float(g.group(9))
        out["spec_acc_rate_per_pos"] = [float(x) for x in g.group(10).split(",")]
        out["spec_dur_begin_ms"] = float(g.group(11))
        out["spec_dur_draft_ms"] = float(g.group(12))
        out["spec_dur_accept_ms"] = float(g.group(13))
    m = list(re.finditer(r"eval time =\s*([0-9.]+) ms /\s*(\d+) tokens \(\s*([0-9.]+) ms per token,\s*([0-9.]+) tokens per second\)", text))
    if m:
        g = m[-1]
        out["eval_ms"] = float(g.group(1))
        out["eval_tokens"] = int(g.group(2))
        out["eval_ms_per_token"] = float(g.group(3))
        out["eval_tok_s"] = float(g.group(4))
    m = list(re.finditer(r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens \(\s*([0-9.]+) ms per token,\s*([0-9.]+) tokens per second\)", text))
    if m:
        g = m[-1]
        out["prompt_ms"] = float(g.group(1))
        out["prompt_tokens"] = int(g.group(2))
        out["prompt_tok_s"] = float(g.group(4))
    m = list(re.finditer(r"cached n_tokens = (\d+)", text))
    if m:
        out["cached_n_tokens"] = int(m[-1].group(1))
    out["checkpoint_mode"] = "checkpoints" if "speculative decoding will use checkpoints" in text else (
        "bounded_rs" if "supports bounded partial sequence removal" in text else "unknown")
    out["n_rs_seq_lines"] = [int(x) for x in re.findall(r"n_rs_seq\s+=\s+(\d+)", text)]
    return out


def run(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stderr_path = out_dir / "stderr.log"
    stdout_path = out_dir / "stdout.log"

    server_args = [
        args.server, "-m", str(ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"),
        "-c", str(args.ctx), "-ngl", "99", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
        "-b", "2048", "-ub", "256", "--no-context-shift", "--jinja", "--metrics", "--slots",
        "--ctx-checkpoints", str(args.ctx_checkpoints), "-np", "1", "--n-cpu-moe", str(args.ncmoe),
        "-t", "8", "-tb", "8", "-lv", "4", "--host", "127.0.0.1", "--port", str(args.port),
    ]
    if args.slot_dir:
        server_args += ["--slot-save-path", str(Path(args.slot_dir)) + os.sep]
    if args.spec != "none":
        if args.spec == "ngram-mod":
            server_args += ["--spec-type", args.spec,
                            "--spec-ngram-mod-n-match", str(args.size_n),
                            "--spec-ngram-mod-n-max", str(args.size_m),
                            "--spec-ngram-mod-n-min", str(args.min_hits)]
        else:
            prefix = {
                "ngram-map-k4v": "--spec-ngram-map-k4v",
                "ngram-map-k": "--spec-ngram-map-k",
                "ngram-simple": "--spec-ngram-simple",
            }[args.spec]
            server_args += ["--spec-type", args.spec,
                            f"{prefix}-size-n", str(args.size_n),
                            f"{prefix}-size-m", str(args.size_m),
                            f"{prefix}-min-hits", str(args.min_hits)]

    env = os.environ.copy()
    env["GGML_VK_ALLOW_GRAPHICS_QUEUE"] = "1"
    stdout = open(stdout_path, "w", encoding="utf-8", errors="replace")
    stderr = open(stderr_path, "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    proc = subprocess.Popen(server_args, stdout=stdout, stderr=stderr, env=env)
    result = {"tag": args.tag, "argv": server_args[1:], "ok": False}
    try:
        if not wait_health(args.port, proc, 600):
            result["error"] = "server did not become healthy"
            return result
        result["load_s"] = round(time.time() - t0, 2)

        prompt = (ROOT / "fixtures" / args.fixture).read_text(encoding="utf-8")
        tpl = post_json(f"http://127.0.0.1:{args.port}/apply-template",
                        {"messages": [{"role": "user", "content": prompt}]})
        tok = post_json(f"http://127.0.0.1:{args.port}/tokenize",
                        {"content": tpl["prompt"], "add_special": False, "parse_special": True})
        result["prompt_n"] = len(tok["tokens"])

        if args.restore:
            r = post_slot(args.port, "restore", args.restore)
            result["restore"] = r
            if not r.get("n_restored"):
                result["error"] = "slot restore failed"
                return result

        if args.warm_save:
            # Prefill once, generate one token, save the prompt+1 KV, then run the
            # real measurement from the cache. Restoring prompt+1 later trims one
            # token, which is inside the recurrent rollback window.
            warm_body = {
                "prompt": tpl["prompt"], "n_predict": args.warm_n_predict,
                "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
                "seed": 42, "stream": False, "cache_prompt": False,
                "ignore_eos": True,
            }
            warm = post_json(f"http://127.0.0.1:{args.port}/completion", warm_body,
                             timeout=args.request_timeout)
            result["warm_prompt_ms"] = (warm.get("timings") or {}).get("prompt_ms")
            result["warm_prompt_n"] = (warm.get("timings") or {}).get("prompt_n")
            r = post_slot(args.port, "save", args.warm_save)
            result["warm_save"] = r
            if not r.get("n_saved"):
                result["error"] = "warm slot save failed"
                return result
            # the idle slot is cleared when a new task starts; load the saved
            # prompt KV back into the slot before the measured request
            r = post_slot(args.port, "restore", args.warm_save)
            result["warm_restore"] = r
            if not r.get("n_restored"):
                result["error"] = "warm slot restore failed"
                return result
            args.restore = args.warm_save

        body = {
            "prompt": tpl["prompt"], "n_predict": args.n_predict,
            "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
            "seed": 42, "stream": True, "cache_prompt": bool(args.restore),
            "timings_per_token": True, "ignore_eos": True,
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/completion", data=data,
                                     headers={"Content-Type": "application/json"})
        marks = {}
        gen_ids = []
        final = None
        req_start = time.time()
        with urllib.request.urlopen(req, timeout=args.request_timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                try:
                    obj = json.loads(line[6:])
                except Exception:
                    continue
                if obj.get("stop"):
                    final = obj
                tim = obj.get("timings") or {}
                n = tim.get("predicted_n") or 0
                if n > 0:
                    marks[n] = tim.get("predicted_ms") or 0.0
                    final = obj
                    for t in obj.get("tokens") or []:
                        gen_ids.append(t)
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
        steady = [d for d in deltas[32:] if d > 0]
        result["p50_ms"] = pct(deltas, 0.50)
        result["p95_ms"] = pct(deltas, 0.95)
        result["steady_tok_s"] = round(1000.0 / statistics.mean(steady), 2) if steady else None
        result["generated_ids"] = gen_ids

        if args.save:
            r = post_slot(args.port, "save", args.save)
            result["save"] = r
        result["ok"] = True
        return result
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=20)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        stdout.close()
        stderr.close()
        time.sleep(3)
        result.update(parse_stats(stderr_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec", default="ngram-map-k4v", choices=["none", "ngram-map-k4v", "ngram-map-k", "ngram-simple", "ngram-mod"])
    ap.add_argument("--size-n", type=int, default=2)
    ap.add_argument("--size-m", type=int, default=3)
    ap.add_argument("--min-hits", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=135168)
    ap.add_argument("--ctx-checkpoints", type=int, default=1)
    ap.add_argument("--ncmoe", type=int, default=6)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--fixture", default="prompt-128k.txt")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--server", default=str(ROOT / "research" / "spec-long" / "build-spec" / "bin" / "llama-server.exe"))
    ap.add_argument("--slot-dir", default=str(ROOT / "research" / "spec-long" / "slots"))
    ap.add_argument("--save", default="")
    ap.add_argument("--restore", default="")
    ap.add_argument("--warm-save", default="", help="cold prefill + warm_n_predict tokens, save slot, then run main request")
    ap.add_argument("--warm-n-predict", type=int, default=0)
    ap.add_argument("--request-timeout", type=float, default=7200.0)
    args = ap.parse_args()
    result = run(args)
    (Path(args.out) / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
