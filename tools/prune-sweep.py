"""Prune at several expert counts, then run the executable code gate on each.

The question this answers: routing-ranked pruning was calibrated on general prose, so the experts
that do precise code (bracket matching, standard-form Roman numerals, exhaustiveness) looked
unused and were dropped. Does ranking on a code corpus instead keep them?

Each candidate is loaded at a small context (16384) so VRAM is not a factor - the gate measures
model quality only. Whichever count passes is then the one measured at 250K for speed.

Usage:
    python tools/prune-sweep.py --counts 208 200 195 --routing results/raw/qwen/routing-code.json
"""
import argparse, json, re, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv-scraper/Scripts/python.exe"
SERVER = ROOT / "build/llama-qwen4/build-vulkan/bin/llama-server.exe"
HOST = "http://127.0.0.1:8099"


def log(msg):
    print(msg, flush=True)


def kill():
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                   capture_output=True)
    time.sleep(4)


def wait_ready(timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(HOST + "/health", timeout=3) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", type=int, nargs="+", required=True)
    ap.add_argument("--routing", required=True)
    ap.add_argument("--outdir", default="models/qwen4")
    ap.add_argument("--gate-tokens", type=int, default=700)
    args = ap.parse_args()

    results = {}
    for k in args.counts:
        gguf = ROOT / args.outdir / f"Qwen4-35B-A3B-IQ1S-c{k}.gguf"
        if not gguf.exists():
            log(f"[{k}] pruning -> {gguf.name}")
            rc = subprocess.run([str(PY), "tools/prune-experts.py", "--keep", str(k),
                                 "--routing", args.routing, "--out", str(gguf)],
                                cwd=ROOT, capture_output=True, text=True)
            if rc.returncode != 0:
                log(f"[{k}] PRUNE FAILED: {rc.stderr[-400:]}")
                continue
        kill()
        env_cmd = (
            f"$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM='1'; "
            f"$p = Start-Process '{SERVER}' -ArgumentList @("
            f"'-m','{gguf}','-ngl','99','-ot','per_layer_token_embd=CPU','--fit','off',"
            f"'-fa','on','-ctk','q4_0','-ctv','q4_0','-np','1','-t','6','-ub','256','-b','1024',"
            f"'--no-warmup','--min-p','0.05','--repeat-penalty','1.05',"
            f"'--host','127.0.0.1','--port','8099','-c','16384') "
            f"-PassThru -WindowStyle Hidden "
            f"-RedirectStandardOutput '{ROOT}/results/raw/qwen/sw{k}.log' "
            f"-RedirectStandardError '{ROOT}/results/raw/qwen/sw{k}.log.err'"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", env_cmd], capture_output=True)
        if not wait_ready():
            log(f"[{k}] LOAD FAILED")
            kill()
            continue

        tag = f"c{k}"
        rc = subprocess.run([str(PY), "tools/code-eval.py", "--tag", tag,
                             "--n-predict", str(args.gate_tokens)],
                            cwd=ROOT, capture_output=True, text=True)
        out = rc.stdout.strip()
        for line in out.splitlines():
            if "code tasks pass" in line or re.match(r"^\[", line):
                log(f"  {line}")
        m = re.search(r"(\d+)/(\d+) code tasks pass", out)
        results[k] = f"{m.group(1)}/{m.group(2)}" if m else "error"
        kill()

    log("\n=== code gate summary (routing-ranked on code corpus) ===")
    for k, v in results.items():
        log(f"  {k:>4} experts: {v}")
    (ROOT / "results/raw/qwen/prune-sweep-code.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
