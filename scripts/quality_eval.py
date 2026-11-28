#!/usr/bin/env python3
"""Repeatable quality comparison: baseline vs global cross-pass KV sharing.

Compares ``INKLING_KV_SHARE=none`` (baseline) with ``INKLING_KV_SHARE=global``
on the same patched llama.cpp b12810 tree and the same prompts:

* perplexity: llama-perplexity, 4K context, four 4K chunks (16,384 tokens),
* retrieval: one cold multi-question prompt at 4K / 32K / 128K,
* coherence: one forced 128-token temp-1.0 continuation at each context,
* memory/KV/decode: typeperf peaks, llama.cpp KV/compute-buffer log lines,
  and server-reported timings.

The harness is intentionally separate from the 500K cold-run path. It makes
no 500K and no 40/50 tok/s claim. Raw outputs land in ``results/raw/<tag>/``;
fixtures are generated under ``fixtures/`` and are git-ignored.

Safety: a real run refuses to start if any llama-*/vk-bench/prefill/strata
process is visible. The guard is checked before every GPU launch. ``--dry-run``
does not start a server, perplexity, or typeperf; it only writes fixtures,
prints the commands, and runs the portable parser/scorer self-test.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import unicodedata
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
RAW = ROOT / "results" / "raw"
MODEL = ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"
DEFAULT_SERVER = ROOT / "build" / "llama-b12810-xkv" / "build-vulkan" / "bin" / "llama-server.exe"
DEFAULT_PPL = ROOT / "build" / "llama-b12810-xkv" / "build-vulkan" / "bin" / "llama-perplexity.exe"
DEFAULT_TOKENIZE = ROOT / "build" / "b12810-vulkan" / "llama-tokenize.exe"

CONTEXTS: dict[str, dict[str, Any]] = {
    "4k": {"ctx": 4608, "prompt": "prompt-4k.txt", "n_cpu_moe": 0},
    "32k": {"ctx": 36864, "prompt": "prompt-32k.txt", "n_cpu_moe": 0},
    "128k": {"ctx": 135168, "prompt": "prompt-128k.txt", "n_cpu_moe": 6},
}
MODES = ("none", "global")
GPU_PREFIXES = ("llama-", "prefill", "strata")
GPU_EXACT = ("vk-bench.exe", "vk-bench")
TYPEPERF_COUNTERS = (
    r"\Process(llama-server)\Working Set",
    r"\Process(llama-server)\Private Bytes",
    r"\Process(llama-server)\Page File Bytes",
    r"\Process(llama-server)\Page File Bytes Peak",
    r"\GPU Process Memory(*)\Dedicated Usage",
    r"\GPU Process Memory(*)\Shared Usage",
    r"\GPU Adapter Memory(*)\Dedicated Usage",
    r"\GPU Adapter Memory(*)\Shared Usage",
    r"\Memory\Available Bytes",
    r"\Memory\Committed Bytes",
    r"\Paging File(_Total)\% Usage",
)

# Needles are inserted at these character fractions of the source document.
# "green/red", "silver/bronze", "Thursday/Friday", "blue/yellow", "4172/4173"
# are deliberate near-duplicate distractors.
NEEDLES: tuple[tuple[float, str], ...] = (
    (0.05, "The library's oldest atlas is bound in green leather. A later atlas is bound in red."),
    (0.25, "The courier's name is Maksim Orlov. He carries the sealed letter."),
    (0.50, "The sealed letter is marked with a silver wolf. Another letter bears a bronze wolf."),
    (0.60, "The observatory's catalog number is 4172. A damaged label reads 4173."),
    (0.75, "The rendezvous is at the old mill on Thursday. The mill is closed on Friday."),
    (0.95, "The second gate is painted blue. The first gate is painted yellow."),
)

QUESTIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "atlas-05",
        "category": "single-needle",
        "q": "What color is the library's oldest atlas bound in?",
        "required": ["green"],
        "forbidden": [],
    },
    {
        "id": "courier-25",
        "category": "single-needle",
        "q": "What is the courier's name?",
        "required": ["maksim", "orlov"],
        "forbidden": [],
    },
    {
        "id": "letter-50",
        "category": "single-needle",
        "q": "What marking is on the sealed letter?",
        "required": ["silver wolf"],
        "forbidden": [],
    },
    {
        "id": "catalog-60",
        "category": "single-needle",
        "q": "What is the observatory's catalog number?",
        "required": ["4172"],
        "forbidden": ["4173"],
    },
    {
        "id": "rendezvous-75",
        "category": "single-needle",
        "q": "Where and on what day is the rendezvous?",
        "required": ["old mill", "thursday"],
        "forbidden": ["friday"],
    },
    {
        "id": "gate-95",
        "category": "single-needle",
        "q": "What color is the second gate painted?",
        "required": ["blue"],
        "forbidden": ["yellow"],
    },
    {
        "id": "distractor-atlas",
        "category": "hard-distractor",
        "q": "Which color is the oldest atlas: green or red?",
        "required": ["green"],
        "forbidden": ["red"],
    },
    {
        "id": "distractor-letter",
        "category": "hard-distractor",
        "q": "Is the sealed letter marked with a silver wolf or a bronze wolf?",
        "required": ["silver wolf"],
        "forbidden": ["bronze"],
    },
    {
        "id": "multihop-courier-letter",
        "category": "multi-hop",
        "q": "What marking is on the letter carried by Maksim Orlov?",
        "required": ["silver wolf"],
        "forbidden": ["bronze"],
    },
    {
        "id": "real-document",
        "category": "real-document",
        "q": "Who is the author of the document above?",
        "required": ["tolstoy"],
        "forbidden": [],
    },
)


class GpuBusy(RuntimeError):
    pass


class HarnessError(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text).strip()


def fmt(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def build_needle_fixture(context: str) -> dict[str, Any]:
    spec = CONTEXTS[context]
    source = FIXTURES / spec["prompt"]
    if not source.exists():
        raise HarnessError(f"missing source fixture: {source}")
    book = read_text(source)
    marker = "\n\nWrite a detailed, accurate summary of the document above."
    base = book.split(marker, 1)[0] if marker in book else book

    parts: list[str] = []
    last = 0
    placements: list[dict[str, Any]] = []
    for fraction, needle in NEEDLES:
        pos = int(len(base) * fraction)
        newline = base.find("\n", pos)
        if newline < 0:
            newline = len(base)
        parts.append(base[last:newline])
        parts.append("\n\n" + needle + "\n\n")
        placements.append({"fraction": fraction, "char": newline, "needle": needle})
        last = newline
    parts.append(base[last:])

    question_lines = [f"{i}. {q['q']}" for i, q in enumerate(QUESTIONS, 1)]
    instruction = (
        "\n\nAnswer the following questions using only the document above. "
        "Reply with one numbered line per question and no explanation or reasoning.\n"
        + "\n".join(question_lines)
    )
    prefix = "".join(parts) + instruction

    prefix_path = FIXTURES / f"needle-{context}-prefix.txt"
    questions_path = FIXTURES / f"needle-{context}-questions.json"
    meta_path = FIXTURES / f"needle-{context}-meta.json"

    def write_if_changed(path: Path, text: str) -> None:
        old = read_text(path) if path.exists() else None
        if old != text:
            path.write_text(text, encoding="utf-8", newline="\n")

    write_if_changed(prefix_path, prefix)
    questions_text = json.dumps(list(QUESTIONS), indent=2, ensure_ascii=False) + "\n"
    write_if_changed(questions_path, questions_text)
    meta = {
        "schema": "inkling-500k/needle-fixture/v1",
        "context": context,
        "source": str(source.relative_to(ROOT)),
        "source_sha256": sha256_text(book),
        "prefix_path": str(prefix_path.relative_to(ROOT)),
        "prefix_sha256": sha256_text(prefix),
        "chars": len(prefix),
        "needles": placements,
        "questions": len(QUESTIONS),
    }
    write_if_changed(meta_path, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return {
        "context": context,
        "source": str(source),
        "source_sha256": meta["source_sha256"],
        "prefix_path": str(prefix_path),
        "prefix_sha256": meta["prefix_sha256"],
        "questions_path": str(questions_path),
        "meta_path": str(meta_path),
        "chars": len(prefix),
        "questions": len(QUESTIONS),
    }


def ensure_fixtures(contexts: list[str], ppl_fixture: Path) -> dict[str, Any]:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"needle": {}, "ppl": {}, "coherence": {}}
    if not ppl_fixture.exists():
        raise HarnessError(f"missing perplexity fixture: {ppl_fixture}")
    result["ppl"] = {
        "path": str(ppl_fixture),
        "sha256": sha256_text(read_text(ppl_fixture)),
        "chars": len(read_text(ppl_fixture)),
    }
    for context in contexts:
        result["needle"][context] = build_needle_fixture(context)
        source = FIXTURES / CONTEXTS[context]["prompt"]
        if not source.exists():
            raise HarnessError(f"missing coherence fixture: {source}")
        text = read_text(source)
        result["coherence"][context] = {
            "path": str(source),
            "sha256": sha256_text(text),
            "chars": len(text),
        }
    return result


def token_count(path: Path, tokenize: Path, model: Path) -> int | None:
    argv = [str(tokenize), "-m", str(model), "-f", str(path), "--show-count", "--no-bos"]
    proc = subprocess.run(
        argv,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
    )
    match = re.search(r"Total number of tokens:\s*(\d+)", proc.stdout + "\n" + proc.stderr)
    return int(match.group(1)) if match else None


def check_context_fit(fixtures: dict[str, Any], tokenize: Path, model: Path) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for context, info in fixtures["needle"].items():
        count = token_count(Path(info["prefix_path"]), tokenize, model)
        ctx = CONTEXTS[context]["ctx"]
        checks[f"needle-{context}"] = {
            "path": info["prefix_path"],
            "tokens": count,
            "ctx": ctx,
            "margin": None if count is None else ctx - count,
            "fits_with_256": count is not None and count + 256 <= ctx,
        }
    for context, info in fixtures["coherence"].items():
        count = token_count(Path(info["path"]), tokenize, model)
        ctx = CONTEXTS[context]["ctx"]
        checks[f"coherence-{context}"] = {
            "path": info["path"],
            "tokens": count,
            "ctx": ctx,
            "margin": None if count is None else ctx - count,
            "fits_with_256": count is not None and count + 256 <= ctx,
        }
    return checks


# ---------------------------------------------------------------------------
# Portable parsers and scorers
# ---------------------------------------------------------------------------


def parse_ppl(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ppl": None,
        "ppl_stderr": None,
        "chunks": None,
        "chunk_ppl": [],
        "bad_alloc": "bad_alloc" in text,
        "ok": False,
    }
    match = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", text)
    if match:
        result["ppl"] = float(match.group(1))
        result["ppl_stderr"] = float(match.group(2))
        result["ok"] = True
    chunks = re.search(r"calculating perplexity over\s+(\d+)\s+chunks", text)
    if chunks:
        result["chunks"] = int(chunks.group(1))
    for index, value in re.findall(r"\[(\d+)\]([0-9.]+)", text):
        result["chunk_ppl"].append({"chunk": int(index), "ppl": float(value)})
    return result


def parse_server_log(text: str) -> dict[str, Any]:
    kv_buffers = [float(x) for x in re.findall(r"Vulkan0 KV buffer size\s*=\s*([0-9.]+)\s*MiB", text)]
    compute_vk = re.search(r"Vulkan0 compute buffer size\s*=\s*([0-9.]+)\s*MiB", text)
    compute_host = re.search(r"Vulkan_Host compute buffer size\s*=\s*([0-9.]+)\s*MiB", text)
    splits = re.search(
        r"graph \(pp bs=\d+, tg bs=\d+\): nodes = \d+ / \d+, splits = (\d+) / (\d+)", text
    )
    n_ctx = re.search(r"llama_context: n_ctx\s+=\s+(\d+)", text)
    loop = re.search(
        r"inkling2_loop:\s+(\d+) passes,\s+(\d+) cache slots,\s+share mode\s+(\d+)\s+\((\w+)\)",
        text,
    )
    return {
        "kv_buffers_mib": kv_buffers,
        "kv_total_mib": round(sum(kv_buffers), 2) if kv_buffers else None,
        "compute_vulkan_mib": float(compute_vk.group(1)) if compute_vk else None,
        "compute_host_mib": float(compute_host.group(1)) if compute_host else None,
        "graph_splits": [int(splits.group(1)), int(splits.group(2))] if splits else None,
        "n_ctx": int(n_ctx.group(1)) if n_ctx else None,
        "passes": int(loop.group(1)) if loop else None,
        "cache_slots": int(loop.group(2)) if loop else None,
        "share_mode": loop.group(4) if loop else None,
        "device_lost": bool(re.search(r"device lost|ErrorDeviceLost|device fault", text, re.I)),
    }


def parse_numbered_answers(text: str, total: int) -> dict[int, str]:
    answers: dict[int, str] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip().strip("*# ")
        match = re.match(r"^(?:Q\s*)?(\d{1,2})\s*[\.\):=,\-]\s*(.+?)\s*$", line, re.I)
        if not match:
            continue
        number = int(match.group(1))
        if 1 <= number <= total:
            answer = match.group(2).strip().strip("*# ")
            if answer:
                answers[number] = answer
    return answers


def score_retrieval(text: str) -> dict[str, Any]:
    numbered = parse_numbered_answers(text, len(QUESTIONS))
    items: list[dict[str, Any]] = []
    passed = 0
    for index, question in enumerate(QUESTIONS, 1):
        candidate = numbered.get(index)
        source = "numbered" if candidate is not None else "whole-text"
        haystack = normalize(candidate if candidate is not None else text)
        missing = [needle for needle in question["required"] if needle.lower() not in haystack]
        # Distractor penalties only apply to an explicit numbered final answer.
        # A whole-text fallback is already a lenient "the fact was found" mode;
        # the document's decoy may legitimately appear in the model's reasoning.
        forbidden = (
            [needle for needle in question["forbidden"] if needle.lower() in haystack]
            if candidate is not None
            else []
        )
        ok = not missing and not forbidden
        if ok:
            passed += 1
        items.append(
            {
                "id": question["id"],
                "category": question["category"],
                "question": question["q"],
                "answer": (candidate if candidate is not None else text)[:400],
                "source": source,
                "passed": ok,
                "missing": missing,
                "forbidden_present": forbidden,
            }
        )
    return {
        "passed": passed,
        "total": len(QUESTIONS),
        "score": passed / len(QUESTIONS) if QUESTIONS else 0.0,
        "numbered_answers": len(numbered),
        "items": items,
    }


def score_coherence(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t") / max(1, len(text))
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    unique_ratio = len(set(words)) / max(1, len(words))
    six_grams = [" ".join(words[i : i + 6]) for i in range(max(0, len(words) - 5))]
    max_repeat = max(collections.Counter(six_grams).values()) if six_grams else 0
    degenerate = (
        not text
        or printable < 0.90
        or unique_ratio < 0.25
        or max_repeat >= 4
    )
    return {
        "chars": len(text),
        "words": len(words),
        "printable_ratio": round(printable, 4),
        "unique_word_ratio": round(unique_ratio, 4),
        "max_sixgram_repeat": max_repeat,
        "degenerate": degenerate,
        "coherent_screen": (not degenerate) and len(words) >= 20,
        "preview": text[:300],
    }


# ---------------------------------------------------------------------------
# Process guard and Windows telemetry
# ---------------------------------------------------------------------------


def list_processes() -> list[tuple[str, str]]:
    try:
        output = subprocess.check_output(
            ["tasklist", "/FO", "CSV", "/NH"],
            text=True,
            errors="replace",
            timeout=30,
        )
    except Exception:
        return []
    rows: list[tuple[str, str]] = []
    for row in csv.reader(io.StringIO(output)):
        if len(row) >= 2:
            rows.append((row[0], row[1]))
    return rows


def is_gpu_process(name: str) -> bool:
    low = name.lower()
    if low in GPU_EXACT:
        return True
    return any(low.startswith(prefix) for prefix in GPU_PREFIXES)


def gpu_busy() -> list[tuple[str, str]]:
    return [(name, pid) for name, pid in list_processes() if is_gpu_process(name)]


def assert_gpu_idle() -> None:
    busy = gpu_busy()
    if busy:
        listing = ", ".join(f"{name} (pid {pid})" for name, pid in busy)
        raise GpuBusy(
            "refusing to launch while another GPU job is visible: "
            + listing
            + ". Wait for the owner to finish; do not share the GPU."
        )


def pagefile_mib() -> int | None:
    try:
        output = subprocess.check_output(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_PageFileUsage).CurrentUsage",
            ],
            text=True,
            errors="replace",
            timeout=30,
        )
        match = re.search(r"\d+", output)
        return int(match.group(0)) if match else None
    except Exception:
        return None


def start_typeperf(path: Path, log_path: Path) -> subprocess.Popen | None:
    argv = ["typeperf", *TYPEPERF_COUNTERS, "-sc", "100000", "-si", "2", "-f", "CSV", "-o", str(path)]
    try:
        return subprocess.Popen(
            argv,
            cwd=str(ROOT),
            stdout=log_path.open("w", encoding="utf-8", errors="replace"),
            stderr=subprocess.STDOUT,
        )
    except Exception:
        return None


def stop_process(proc: subprocess.Popen | None, name: str, timeout: float = 30.0) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=10)
        except Exception:
            pass


def parse_counters(path: Path, pid: int) -> dict[str, Any]:
    result: dict[str, Any] = {"samples": 0}
    if not path.exists():
        result["error"] = "counters.csv missing"
        return result
    try:
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            rows = list(csv.reader(handle))
    except Exception as exc:  # pragma: no cover - corrupt CSV is recorded, not raised
        result["error"] = f"counters.csv unreadable: {exc}"
        return result
    if len(rows) < 2:
        result["error"] = "counters.csv has no samples"
        return result
    header = rows[0]
    data = rows[1:]
    result["samples"] = len(data)

    def indices(*patterns: str) -> list[int]:
        out: list[int] = []
        for i, name in enumerate(header):
            if all(pattern in name for pattern in patterns):
                out.append(i)
        return out

    def values(idx: list[int]) -> list[float]:
        out: list[float] = []
        for row in data:
            for i in idx:
                try:
                    out.append(float(row[i]))
                except (IndexError, ValueError):
                    pass
        return out

    def mib(value: float) -> float:
        return round(value / (1024 * 1024), 1)

    groups = {
        "process_working_set_mib": indices("Process(llama-server)", "Working Set"),
        "process_private_mib": indices("Process(llama-server)", "Private Bytes"),
        "gpu_process_dedicated_mib": indices("GPU Process Memory", f"pid_{pid}_", "Dedicated Usage"),
        "gpu_process_shared_mib": indices("GPU Process Memory", f"pid_{pid}_", "Shared Usage"),
        "gpu_adapter_dedicated_mib": indices("GPU Adapter Memory", "Dedicated Usage"),
        "gpu_adapter_shared_mib": indices("GPU Adapter Memory", "Shared Usage"),
        "available_mib": indices("Memory", "Available Bytes"),
        "pagefile_pct": indices("Paging File(_Total)", "% Usage"),
    }
    for key, idx in groups.items():
        vals = values(idx)
        if not vals:
            continue
        if key == "available_mib":
            result["available_mib_min"] = mib(min(vals))
        elif key == "pagefile_pct":
            result["pagefile_pct_max"] = round(max(vals), 2)
        else:
            result[key + "_max"] = mib(max(vals))
    return result


# ---------------------------------------------------------------------------
# HTTP / server
# ---------------------------------------------------------------------------


def post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def wait_health(port: int, proc: subprocess.Popen, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                body = json.loads(response.read())
            if body.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def completion(
    port: int,
    prompt: str,
    n_predict: int,
    temperature: float,
    seed: int,
    ignore_eos: bool,
    timeout_s: float,
    sse_path: Path,
) -> dict[str, Any]:
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.0,
        "seed": seed,
        "stream": True,
        "cache_prompt": False,
        "timings_per_token": True,
        "return_progress": True,
        "ignore_eos": ignore_eos,
    }
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    content: list[str] = []
    reasoning: list[str] = []
    final: dict[str, Any] | None = None
    last_timings: dict[str, Any] | None = None
    marks: dict[int, float] = {}
    started = time.monotonic()
    ttft: float | None = None
    with urllib.request.urlopen(request, timeout=timeout_s) as response, sse_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as sse:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("content"):
                if ttft is None:
                    ttft = round(time.monotonic() - started, 3)
                content.append(obj["content"])
            if obj.get("reasoning_content"):
                if ttft is None:
                    ttft = round(time.monotonic() - started, 3)
                reasoning.append(obj["reasoning_content"])
            timings = obj.get("timings") or {}
            if timings:
                last_timings = timings
            predicted = timings.get("predicted_n") or 0
            if predicted > 0:
                marks[int(predicted)] = float(timings.get("predicted_ms") or 0.0)
            if obj.get("stop"):
                final = obj
            sanitized = dict(obj)
            if "prompt" in sanitized:
                sanitized["prompt"] = "<omitted>"
            sse.write(f"{time.monotonic() - started:.3f}\t{json.dumps(sanitized, ensure_ascii=False)}\n")

    if final is None:
        raise HarnessError("stream ended without a final stop event")
    timings = final.get("timings") or last_timings or {}
    if not timings or "prompt_n" not in timings:
        raise HarnessError("final event has no timings")

    ordered = sorted(marks.items())
    deltas = [ordered[i][1] - ordered[i - 1][1] for i in range(1, len(ordered))]
    steady = [d for d in deltas[32:] if d > 0]

    def percentile(values: list[float], q: float) -> float | None:
        if not values:
            return None
        values = sorted(values)
        index = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
        return round(values[index], 2)

    return {
        "ok": True,
        "request_wall_s": round(time.monotonic() - started, 2),
        "ttft_s": ttft,
        "cache_n": timings.get("cache_n"),
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_tok_s": round(float(timings.get("prompt_per_second") or 0.0), 2),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "decode_tok_s": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "p50_ms": percentile(deltas, 0.50),
        "p95_ms": percentile(deltas, 0.95),
        "steady_tok_s": round(1000.0 / (sum(steady) / len(steady)), 2) if steady else None,
        "truncated": bool(final.get("truncated")),
        "stop_type": final.get("stop_type"),
        "content": "".join(content),
        "reasoning_content": "".join(reasoning),
    }


def server_argv(args: argparse.Namespace, context: str, port: int) -> list[str]:
    spec = CONTEXTS[context]
    return [
        str(args.server),
        "-m",
        str(args.model),
        "-c",
        str(spec["ctx"]),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-ctk",
        "q4_0",
        "-ctv",
        "q4_0",
        "-b",
        "2048",
        "-ub",
        "256",
        "--no-context-shift",
        "--jinja",
        "--metrics",
        "--slots",
        "--ctx-checkpoints",
        "0",
        "-np",
        "1",
        "--n-cpu-moe",
        str(spec["n_cpu_moe"]),
        "-t",
        "8",
        "-tb",
        "8",
        "-lv",
        "4",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]


def ppl_argv(args: argparse.Namespace) -> list[str]:
    return [
        str(args.perplexity),
        "-m",
        str(args.model),
        "-f",
        str(args.ppl_fixture),
        "-c",
        str(args.ppl_ctx),
        "-b",
        "2048",
        "-ub",
        "256",
        "-ngl",
        "99",
        "--n-cpu-moe",
        "0",
        "-fa",
        "on",
        "-ctk",
        "q4_0",
        "-ctv",
        "q4_0",
        "--chunks",
        str(args.ppl_chunks),
        "-t",
        "8",
        "-tb",
        "8",
    ]


# ---------------------------------------------------------------------------
# Run stages
# ---------------------------------------------------------------------------


def run_ppl(args: argparse.Namespace, mode: str, out_dir: Path) -> dict[str, Any]:
    assert_gpu_idle()
    case_dir = out_dir / f"ppl-{mode}"
    case_dir.mkdir(parents=True, exist_ok=True)
    argv = ppl_argv(args)
    write_json(case_dir / "argv.json", {"argv": argv, "mode": mode, "env": {"INKLING_KV_SHARE": mode}})
    env = os.environ.copy()
    env["INKLING_KV_SHARE"] = mode
    env["GGML_VK_ALLOW_GRAPHICS_QUEUE"] = "1"
    pf_before = pagefile_mib()
    started = time.monotonic()
    result: dict[str, Any] = {
        "mode": mode,
        "argv": argv,
        "env": {"INKLING_KV_SHARE": mode},
        "started": now_iso(),
        "ok": False,
    }
    stdout_path = case_dir / "stdout.log"
    stderr_path = case_dir / "stderr.log"
    try:
        with stdout_path.open("w", encoding="utf-8", errors="replace") as stdout, stderr_path.open(
            "w", encoding="utf-8", errors="replace"
        ) as stderr:
            proc = subprocess.run(
                argv,
                cwd=str(ROOT),
                env=env,
                stdout=stdout,
                stderr=stderr,
                timeout=args.ppl_timeout_minutes * 60,
            )
        text = read_text(stdout_path) + "\n" + read_text(stderr_path)
        result.update(parse_ppl(text))
        result["exit_code"] = proc.returncode
        result["duration_s"] = round(time.monotonic() - started, 1)
        result["ok"] = result["exit_code"] == 0 and bool(result["ppl"] is not None)
        if not result["ok"] and "error" not in result:
            result["error"] = "llama-perplexity produced no Final estimate"
    except subprocess.TimeoutExpired:
        result["error"] = f"timeout after {args.ppl_timeout_minutes} min"
        result["duration_s"] = round(time.monotonic() - started, 1)
    except Exception as exc:
        result["error"] = str(exc)
        result["duration_s"] = round(time.monotonic() - started, 1)
    result["pagefile_before_mib"] = pf_before
    result["pagefile_after_mib"] = pagefile_mib()
    if pf_before is not None and result["pagefile_after_mib"] is not None:
        result["pagefile_delta_mib"] = result["pagefile_after_mib"] - pf_before
    write_json(case_dir / "result.json", result)
    return result


def start_watchdog(args: argparse.Namespace, pid: int, stderr_path: Path, log_path: Path) -> subprocess.Popen | None:
    script = ROOT / "scripts" / "watchdog.ps1"
    argv = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        "-ServerPid",
        str(pid),
        "-LogPath",
        str(stderr_path),
        "-StallMinutes",
        str(args.stall_minutes),
        "-DeadlineMinutes",
        str(args.request_timeout_minutes + 10),
        "-PagefileGrowthMiB",
        "512",
    ]
    try:
        return subprocess.Popen(
            argv,
            cwd=str(ROOT),
            stdout=log_path.open("w", encoding="utf-8", errors="replace"),
            stderr=subprocess.STDOUT,
        )
    except Exception:
        return None


def run_server_case(
    args: argparse.Namespace,
    context: str,
    mode: str,
    out_dir: Path,
    fixtures: dict[str, Any],
    stages: set[str],
    port: int,
) -> dict[str, Any]:
    assert_gpu_idle()
    spec = CONTEXTS[context]
    case_dir = out_dir / f"{context}-{mode}"
    case_dir.mkdir(parents=True, exist_ok=True)
    argv = server_argv(args, context, port)
    env = os.environ.copy()
    env["INKLING_KV_SHARE"] = mode
    env["GGML_VK_ALLOW_GRAPHICS_QUEUE"] = "1"
    (case_dir / "server.pid").unlink(missing_ok=True)
    (case_dir / "watchdog.txt").unlink(missing_ok=True)
    write_json(
        case_dir / "argv.json",
        {"argv": argv, "mode": mode, "context": context, "env": {"INKLING_KV_SHARE": mode}},
    )
    if not port_free(port):
        result = {"context": context, "mode": mode, "ok": False, "error": f"port {port} already in use"}
        write_json(case_dir / "result.json", result)
        return result

    stdout_path = case_dir / "server.stdout.log"
    stderr_path = case_dir / "server.stderr.log"
    counters_path = case_dir / "counters.csv"
    typeperf_log = case_dir / "typeperf.log"
    watchdog_log = case_dir / "watchdog.log"
    ret_sse = case_dir / "retrieval.sse.tsv"
    coh_sse = case_dir / "coherence.sse.tsv"

    pf_before = pagefile_mib()
    started = time.monotonic()
    result: dict[str, Any] = {
        "context": context,
        "ctx_size": spec["ctx"],
        "mode": mode,
        "n_cpu_moe": spec["n_cpu_moe"],
        "argv": argv,
        "env": {"INKLING_KV_SHARE": mode},
        "started": now_iso(),
        "ok": False,
    }
    stdout_handle = stdout_path.open("w", encoding="utf-8", errors="replace")
    stderr_handle = stderr_path.open("w", encoding="utf-8", errors="replace")
    proc: subprocess.Popen | None = None
    tp: subprocess.Popen | None = None
    wd: subprocess.Popen | None = None
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(ROOT),
            env=env,
            stdout=stdout_handle,
            stderr=stderr_handle,
        )
        (case_dir / "server.pid").write_text(str(proc.pid), encoding="utf-8")
        tp = start_typeperf(counters_path, typeperf_log)
        wd = start_watchdog(args, proc.pid, stderr_path, watchdog_log)
        if not wait_health(port, proc, args.load_timeout_minutes * 60):
            raise HarnessError("server did not become healthy")
        result["load_s"] = round(time.monotonic() - started, 2)

        pages: dict[str, Any] = {}
        if "retrieval" in stages:
            needle_prompt = read_text(Path(fixtures["needle"][context]["prefix_path"]))
            template = post_json(
                f"http://127.0.0.1:{port}/apply-template",
                {"messages": [{"role": "user", "content": needle_prompt}]},
                timeout=600,
            )
            tokenized = post_json(
                f"http://127.0.0.1:{port}/tokenize",
                {"content": template["prompt"], "add_special": False, "parse_special": True},
                timeout=600,
            )
            pages["retrieval_prompt_tokens"] = len(tokenized.get("tokens", []))
            if pages["retrieval_prompt_tokens"] + args.n_predict > spec["ctx"]:
                raise HarnessError(
                    f"retrieval prompt {pages['retrieval_prompt_tokens']} + {args.n_predict} "
                    f"exceeds context {spec['ctx']}"
                )
            retrieval = completion(
                port,
                template["prompt"],
                n_predict=args.n_predict,
                temperature=0.0,
                seed=args.seed,
                ignore_eos=False,
                timeout_s=args.request_timeout_minutes * 60,
                sse_path=ret_sse,
            )
            (case_dir / "retrieval.txt").write_text(retrieval["content"], encoding="utf-8", newline="\n")
            (case_dir / "retrieval.reasoning.txt").write_text(
                retrieval["reasoning_content"], encoding="utf-8", newline="\n"
            )
            scored_text = retrieval["content"] or retrieval["reasoning_content"]
            retrieval["scored_text_source"] = "content" if retrieval["content"] else "reasoning_content"
            retrieval["scored"] = score_retrieval(scored_text)
            result["retrieval"] = retrieval
            write_json(case_dir / "retrieval.json", retrieval)

        if "coherence" in stages:
            coherence_prompt = read_text(Path(fixtures["coherence"][context]["path"]))
            template = post_json(
                f"http://127.0.0.1:{port}/apply-template",
                {"messages": [{"role": "user", "content": coherence_prompt}]},
                timeout=600,
            )
            tokenized = post_json(
                f"http://127.0.0.1:{port}/tokenize",
                {"content": template["prompt"], "add_special": False, "parse_special": True},
                timeout=600,
            )
            pages["coherence_prompt_tokens"] = len(tokenized.get("tokens", []))
            if pages["coherence_prompt_tokens"] + args.n_predict > spec["ctx"]:
                raise HarnessError(
                    f"coherence prompt {pages['coherence_prompt_tokens']} + {args.n_predict} "
                    f"exceeds context {spec['ctx']}"
                )
            coherence = completion(
                port,
                template["prompt"],
                n_predict=args.n_predict,
                temperature=1.0,
                seed=args.seed,
                ignore_eos=True,
                timeout_s=args.request_timeout_minutes * 60,
                sse_path=coh_sse,
            )
            (case_dir / "coherence.txt").write_text(coherence["content"], encoding="utf-8", newline="\n")
            (case_dir / "coherence.reasoning.txt").write_text(
                coherence["reasoning_content"], encoding="utf-8", newline="\n"
            )
            coherence_text = coherence["content"] or coherence["reasoning_content"]
            coherence["scored_text_source"] = "content" if coherence["content"] else "reasoning_content"
            coherence["scored"] = score_coherence(coherence_text)
            coherence["forced_128"] = coherence.get("predicted_n") == args.n_predict
            result["coherence"] = coherence
            write_json(case_dir / "coherence.json", coherence)

        result["pages"] = pages
        if result.get("retrieval", {}).get("truncated"):
            raise HarnessError("retrieval request was truncated")
        if result.get("coherence", {}).get("truncated"):
            raise HarnessError("coherence request was truncated")
        if result.get("retrieval", {}).get("cache_n") not in (0, None):
            raise HarnessError("retrieval cache_n is not 0; the request was not cold")
        result["ok"] = True
    except Exception as exc:
        result["error"] = str(exc)
    finally:
        stop_process(proc, "llama-server", timeout=30)
        stop_process(tp, "typeperf", timeout=10)
        stop_process(wd, "watchdog", timeout=10)
        stdout_handle.close()
        stderr_handle.close()
        result["duration_s"] = round(time.monotonic() - started, 1)
        result["pagefile_before_mib"] = pf_before
        result["pagefile_after_mib"] = pagefile_mib()
        if pf_before is not None and result["pagefile_after_mib"] is not None:
            result["pagefile_delta_mib"] = result["pagefile_after_mib"] - pf_before

    log_text = read_text(stderr_path) if stderr_path.exists() else ""
    result["log"] = parse_server_log(log_text)
    try:
        server_pid = int((case_dir / "server.pid").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        server_pid = 0
    result["memory"] = parse_counters(counters_path, server_pid)
    if (case_dir / "watchdog.txt").exists():
        result["watchdog"] = read_text(case_dir / "watchdog.txt")
    if result.get("log", {}).get("device_lost"):
        result["ok"] = False
        result.setdefault("error", "device lost or device fault in server log")
    write_json(case_dir / "result.json", result)
    return result


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def build_summary(tag: str, result: dict[str, Any], dry_run: bool = False) -> str:
    lines: list[str] = [f"# Quality eval {tag}", ""]
    if dry_run:
        lines += ["**DRY RUN — no server, perplexity, or typeperf process was started.**", ""]
    lines += [
        f"Generated: {result.get('generated', now_iso())}",
        f"Build: `{result.get('inputs', {}).get('server', {}).get('path', '-')}`",
        f"Model: `{result.get('inputs', {}).get('model', {}).get('path', '-')}`",
        "",
        "Baseline is `INKLING_KV_SHARE=none` in the patched tree; global is "
        "`INKLING_KV_SHARE=global`. Only that variable and the mode label differ.",
        "",
    ]

    ppl_rows = result.get("ppl", [])
    lines += ["## Perplexity (4K context, four 4K chunks = 16,384 tokens)", ""]
    if ppl_rows:
        lines += [
            "| Mode | PPL | +/- | delta vs none | chunks | seconds | status |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        base = next((row.get("ppl") for row in ppl_rows if row.get("mode") == "none" and row.get("ppl")), None)
        for row in ppl_rows:
            delta = None
            if base and row.get("ppl"):
                delta = (row["ppl"] - base) / base * 100.0
            delta_text = f"{fmt(delta, 2)}%" if delta is not None else "-"
            lines.append(
                f"| {row.get('mode')} | {fmt(row.get('ppl'), 4)} | {fmt(row.get('ppl_stderr'), 4)} | "
                f"{delta_text} | {row.get('chunks', '-')} | {fmt(row.get('duration_s'), 1)} | "
                f"{'ok' if row.get('ok') else 'FAIL'} |"
            )
        if base:
            lines += ["", "PPL gate from the cross-pass note: <= 10% delta. Measured delta is reported above, not hidden.", ""]
        else:
            lines += [""]
    else:
        lines += ["Not run.", ""]

    runs = result.get("runs", [])
    lines += ["## Context runs: retrieval, coherence, decode, KV", ""]
    if runs:
        lines += [
            "| Context | Mode | KV total MiB | KV buffers MiB | Compute Vk/Host MiB | Prefill tok/s | Decode tok/s | Retrieval | Coherence |",
            "|---|---|---:|---|---:|---:|---:|---|---|",
        ]
        for run in runs:
            ret = run.get("retrieval") or {}
            coh = run.get("coherence") or {}
            scored = ret.get("scored") or {}
            log = run.get("log") or {}
            retrieval_text = (
                f"{scored.get('passed', '-')}/{scored.get('total', '-')}"
                if ret
                else "-"
            )
            coherence_text = (
                ("screen-pass" if coh.get("scored", {}).get("coherent_screen") else "screen-fail")
                + ("" if coh.get("forced_128") else " (not 128)")
                if coh
                else "-"
            )
            lines.append(
                f"| {run.get('context')} | {run.get('mode')} | {fmt(log.get('kv_total_mib'), 2)} | "
                f"{'/'.join(fmt(x, 2) for x in log.get('kv_buffers_mib', [])) or '-'} | "
                f"{fmt(log.get('compute_vulkan_mib'), 2)}/{fmt(log.get('compute_host_mib'), 2)} | "
                f"{fmt(ret.get('prompt_tok_s') or coh.get('prompt_tok_s'), 2)} | "
                f"{fmt(coh.get('decode_tok_s') or ret.get('decode_tok_s'), 2)} | "
                f"{retrieval_text} | {coherence_text} |"
            )
        lines += [""]
    else:
        lines += ["Not run.", ""]

    if any(run.get("retrieval") for run in runs):
        lines += ["## Retrieval detail", ""]
        lines += ["| Context | Mode | Passed | Numbered answers | Failed ids |", "|---|---|---:|---:|---|"]
        for run in runs:
            ret = run.get("retrieval")
            if not ret:
                continue
            scored = ret.get("scored") or {}
            failed = ", ".join(item["id"] for item in scored.get("items", []) if not item.get("passed"))
            lines.append(
                f"| {run.get('context')} | {run.get('mode')} | {scored.get('passed', '-')}/{scored.get('total', '-')} | "
                f"{scored.get('numbered_answers', '-')} | {failed or '-'} |"
            )
        lines += [
            "",
            "Retrieval is one cold multi-question prompt per context/mode. The server forces a full "
            "prompt reprocess for this model (SWA/hybrid memory), so per-question prefix reuse is not "
            "available; this is recorded in the raw log, not assumed. Scores are exact-token/contains "
            "checks; the full output and per-item answers are in `retrieval.json`.",
            "",
        ]

    if any(run.get("coherence") for run in runs):
        lines += ["## Coherence detail (temp 1.0, 128 tokens requested)", ""]
        lines += [
            "| Context | Mode | Predicted | Forced 128 | Words | Unique ratio | Max 6-gram repeat | Screen | Output |",
            "|---|---|---:|---|---:|---:|---:|---|---|",
        ]
        for run in runs:
            coh = run.get("coherence")
            if not coh:
                continue
            scored = coh.get("scored") or {}
            lines.append(
                f"| {run.get('context')} | {run.get('mode')} | {coh.get('predicted_n', '-')} | "
                f"{'yes' if coh.get('forced_128') else 'no'} | {scored.get('words', '-')} | "
                f"{fmt(scored.get('unique_word_ratio'), 3)} | {scored.get('max_sixgram_repeat', '-')} | "
                f"{'pass' if scored.get('coherent_screen') else 'FAIL'} | "
                f"`{run.get('context')}-{run.get('mode')}/coherence.txt` |"
            )
        lines += [
            "",
            "The screen flags empty/non-printable output, low diversity, and repeated 6-grams. "
            "It is not a substitute for reading the 128-token output.",
            "",
        ]

    if runs:
        lines += ["## Memory (typeperf peaks, 2 s samples)", ""]
        lines += [
            "| Context | Mode | Adapter dedicated MiB | Adapter shared MiB | Process private MiB | Available RAM min MiB | Page-file delta MiB |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for run in runs:
            mem = run.get("memory") or {}
            lines.append(
                f"| {run.get('context')} | {run.get('mode')} | "
                f"{fmt(mem.get('gpu_adapter_dedicated_mib_max'), 1)} | "
                f"{fmt(mem.get('gpu_adapter_shared_mib_max'), 1)} | "
                f"{fmt(mem.get('process_private_mib_max'), 1)} | "
                f"{fmt(mem.get('available_mib_min'), 1)} | "
                f"{fmt(run.get('pagefile_delta_mib'), 1)} |"
            )
        lines += ["", "GPU memory is the peak reported per-instance value; the AMD adapter carries the model. "
                  "Process memory is the llama-server process. A 2 s sample can miss a sub-sample peak.", ""]

    lines += ["## Comparison deltas", ""]
    by_context: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    for run in runs:
        by_context[run.get("context", "?")][run.get("mode", "?")] = run
    lines += [
        "| Context | KV total none -> global (MiB) | KV reduction | Decode none -> global (tok/s) | Decode delta | Retrieval none -> global |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for context, pair in by_context.items():
        none = pair.get("none") or {}
        glob = pair.get("global") or {}
        none_kv = (none.get("log") or {}).get("kv_total_mib")
        glob_kv = (glob.get("log") or {}).get("kv_total_mib")
        kv_reduction = (
            f"{(none_kv - glob_kv) / none_kv * 100:.2f}%"
            if none_kv and glob_kv is not None
            else "-"
        )
        none_dec = (none.get("coherence") or {}).get("decode_tok_s") or (
            none.get("retrieval") or {}
        ).get("decode_tok_s")
        glob_dec = (glob.get("coherence") or {}).get("decode_tok_s") or (
            glob.get("retrieval") or {}
        ).get("decode_tok_s")
        dec_delta = (
            f"{(glob_dec - none_dec) / none_dec * 100:+.2f}%"
            if none_dec and glob_dec
            else "-"
        )
        none_ret = ((none.get("retrieval") or {}).get("scored") or {}).get("passed")
        glob_ret = ((glob.get("retrieval") or {}).get("scored") or {}).get("passed")
        ret_delta = (
            f"{none_ret} -> {glob_ret}"
            if none_ret is not None and glob_ret is not None
            else "-"
        )
        lines.append(
            f"| {context} | {fmt(none_kv, 2)} -> {fmt(glob_kv, 2)} | {kv_reduction} | "
            f"{fmt(none_dec, 2)} -> {fmt(glob_dec, 2)} | {dec_delta} | {ret_delta} |"
        )
    lines += [
        "",
        "## Claims this harness does not make",
        "",
        "- No 500K completion and no 40/50 tok/s claim. This harness stops at 128K.",
        "- No quality certificate from the heuristic coherence screen; read the outputs.",
        "- No aggregate retrieval score that hides failures; per-item results are in the JSON.",
        "",
        f"Raw directory: `{result.get('out_dir', '-')}`",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dry run / self-test
# ---------------------------------------------------------------------------


def self_test() -> list[tuple[str, bool]]:
    checks: list[tuple[str, bool]] = []

    good = "\n".join(
        [
            "1. green",
            "2. Maksim Orlov",
            "3. silver wolf",
            "4. 4172",
            "5. old mill on Thursday",
            "6. blue",
            "7. green",
            "8. silver wolf",
            "9. silver wolf",
            "10. Leo Tolstoy",
        ]
    )
    scored = score_retrieval(good)
    checks.append(("retrieval good output is 10/10", scored["passed"] == 10 and scored["total"] == 10))

    bad = good.replace("1. green", "1. red").replace("8. silver wolf", "8. bronze wolf")
    scored_bad = score_retrieval(bad)
    checks.append(("retrieval distractor failures are detected", scored_bad["passed"] == 8))

    no_numbers = "The oldest atlas is green. Maksim Orlov carries the letter marked with a silver wolf."
    no_numbers_score = score_retrieval(no_numbers)
    checks.append(
        (
            "retrieval falls back to whole text",
            no_numbers_score["numbered_answers"] == 0 and no_numbers_score["passed"] >= 4,
        )
    )

    coherent = (
        "The passage follows several families through the opening of the 1805 campaign. "
        "Anna Pavlovna hosts a reception, Prince Vasili maneuvers for his children, and "
        "Prince Andrew leaves for the army after a strained evening with his wife. "
        "The narrator moves between drawing rooms and the field, keeping the tone dry."
    )
    coherence = score_coherence(coherent)
    checks.append(("coherent prose passes the screen", coherence["coherent_screen"] is True))

    repeated = "A silver wolf. " * 40
    repeated_score = score_coherence(repeated)
    checks.append(("repetition is flagged", repeated_score["degenerate"] is True))

    ppl = parse_ppl("perplexity: calculating perplexity over 4 chunks, n_ctx=4096\nFinal estimate: PPL = 8.9100 +/- 0.23650\n")
    checks.append(("PPL parser", ppl["ok"] and ppl["ppl"] == 8.91 and ppl["chunks"] == 4))

    log = (
        "llama_kv_cache:    Vulkan0 KV buffer size =   162.00 MiB\n"
        "llama_kv_cache:    Vulkan0 KV buffer size =    56.25 MiB\n"
        "sched_reserve:    Vulkan0 compute buffer size =   134.27 MiB\n"
        "sched_reserve: Vulkan_Host compute buffer size =    60.39 MiB\n"
        "sched_reserve: graph (pp bs=256, tg bs=1): nodes = 1 / 1, splits = 2 / 2\n"
        "inkling2_loop: 3 passes, 44 cache slots, share mode 3 (global)\n"
    )
    parsed = parse_server_log(log)
    checks.append(
        (
            "server-log parser",
            parsed["kv_total_mib"] == 218.25
            and parsed["compute_vulkan_mib"] == 134.27
            and parsed["cache_slots"] == 44
            and parsed["share_mode"] == "global",
        )
    )
    return checks


def dry_run(args: argparse.Namespace, fixtures: dict[str, Any], out_dir: Path) -> int:
    checks = self_test()
    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    if failed:
        print(f"self-test failed: {failed}", file=sys.stderr)
        return 1

    fit = None
    if args.check_tokens:
        print("counting fixture tokens with llama-tokenize (CPU only)...")
        fit = check_context_fit(fixtures, args.tokenize, args.model)
        for name, info in fit.items():
            print(
                f"  {name}: tokens={info['tokens']} ctx={info['ctx']} "
                f"margin={info['margin']} fits={info['fits_with_256']}"
            )
        if any(not info["fits_with_256"] for info in fit.values()):
            print("a fixture does not fit its context with a 256-token margin", file=sys.stderr)
            return 1

    if "ppl" in args.stages:
        print("\nPlanned perplexity runs:")
        for mode in args.modes:
            print(f"  [{mode}] " + " ".join(ppl_argv(args)))
    if {"retrieval", "coherence"} & args.stages:
        print("\nPlanned server runs:")
        port = args.port_base
        for context in args.contexts:
            for mode in args.modes:
                print(f"  [{context}/{mode}] INKLING_KV_SHARE={mode} " + " ".join(server_argv(args, context, port)))
                if "retrieval" in args.stages:
                    print(f"    retrieval: needle-{context}-prefix.txt, {len(QUESTIONS)} questions, greedy, n_predict={args.n_predict}")
                if "coherence" in args.stages:
                    print(f"    coherence: fixtures/{CONTEXTS[context]['prompt']}, temp 1.0, n_predict={args.n_predict}")
                port += 1

    payload = {
        "schema": "inkling-500k/quality-eval/v1",
        "tag": args.tag,
        "dry_run": True,
        "generated": now_iso(),
        "out_dir": str(out_dir),
        "contexts": args.contexts,
        "modes": args.modes,
        "stages": sorted(args.stages),
        "inputs": {
            "model": {"path": str(args.model), "size": args.model.stat().st_size},
            "server": {"path": str(args.server), "sha256": sha256_file(args.server)},
            "perplexity": {"path": str(args.perplexity), "sha256": sha256_file(args.perplexity)},
            "fixtures": fixtures,
        },
        "token_fit": fit,
        "self_test": [{"name": name, "ok": ok} for name, ok in checks],
        "commands": {
            "ppl": {mode: ppl_argv(args) for mode in args.modes},
            "server": {
                f"{context}-{mode}": server_argv(args, context, args.port_base + i)
                for i, (context, mode) in enumerate(
                    (context, mode) for context in args.contexts for mode in args.modes
                )
            },
        },
    }
    write_json(out_dir / "dry-run.json", payload)
    print(f"\nDRY RUN OK; wrote {out_dir / 'dry-run.json'}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_list(value: str) -> list[str]:
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--stage", default="all", choices=["all", "ppl", "retrieval", "coherence"])
    parser.add_argument("--contexts", default="4k,32k,128k")
    parser.add_argument("--modes", default="none,global")
    parser.add_argument("--server", default=str(DEFAULT_SERVER))
    parser.add_argument("--perplexity", default=str(DEFAULT_PPL))
    parser.add_argument("--tokenize", default=str(DEFAULT_TOKENIZE))
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--ppl-fixture", default=str(FIXTURES / "prompt-32k.txt"))
    parser.add_argument("--ppl-ctx", type=int, default=4096)
    parser.add_argument("--ppl-chunks", type=int, default=4)
    parser.add_argument("--n-predict", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port-base", type=int, default=8120)
    parser.add_argument("--load-timeout-minutes", type=float, default=15.0)
    parser.add_argument("--request-timeout-minutes", type=float, default=240.0)
    parser.add_argument("--ppl-timeout-minutes", type=float, default=30.0)
    parser.add_argument("--stall-minutes", type=float, default=20.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-tokens", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    args.contexts = parse_list(args.contexts)
    if not args.contexts:
        parser.error("--contexts must not be empty")
    unknown = [context for context in args.contexts if context not in CONTEXTS]
    if unknown:
        parser.error(f"unknown context(s): {unknown}; choose from {list(CONTEXTS)}")
    modes = []
    for mode in parse_list(args.modes):
        if mode in ("baseline", "none"):
            modes.append("none")
        elif mode in ("shared", "global"):
            modes.append("global")
        else:
            parser.error(f"unknown mode: {mode}; choose none/global")
    args.modes = list(dict.fromkeys(modes))
    if not args.modes:
        parser.error("--modes must not be empty")
    args.stages = {"ppl", "retrieval", "coherence"} if args.stage == "all" else {args.stage}

    args.server = Path(args.server)
    args.perplexity = Path(args.perplexity)
    args.tokenize = Path(args.tokenize)
    args.model = Path(args.model)
    args.ppl_fixture = Path(args.ppl_fixture)
    if not args.tag:
        args.tag = "quality-eval-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    args.tag = re.sub(r"[^A-Za-z0-9._-]+", "-", args.tag).strip("-") or "quality-eval"
    out_dir = Path(args.out) if args.out else RAW / args.tag

    if args.self_test:
        checks = self_test()
        failed = [name for name, ok in checks if not ok]
        for name, ok in checks:
            print(f"  [{'ok' if ok else 'FAIL'}] {name}")
        return 1 if failed else 0

    try:
        for path, label in (
            (args.server, "llama-server"),
            (args.perplexity, "llama-perplexity"),
            (args.model, "model"),
        ):
            if not path.exists():
                raise HarnessError(f"missing {label}: {path}")
        if args.check_tokens and not args.tokenize.exists():
            raise HarnessError(f"missing llama-tokenize: {args.tokenize}")
        fixtures = ensure_fixtures(args.contexts, args.ppl_fixture)
        if args.dry_run:
            return dry_run(args, fixtures, out_dir)
        assert_gpu_idle()
    except GpuBusy as exc:
        print(f"GPU GUARD: {exc}", file=sys.stderr)
        return 2
    except HarnessError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": "inkling-500k/quality-eval/v1",
        "tag": args.tag,
        "dry_run": False,
        "generated": now_iso(),
        "out_dir": str(out_dir),
        "contexts": args.contexts,
        "modes": args.modes,
        "stages": sorted(args.stages),
        "inputs": {
            "model": {
                "path": str(args.model),
                "size": args.model.stat().st_size,
                "sha256": sha256_file(args.model),
            },
            "server": {"path": str(args.server), "sha256": sha256_file(args.server)},
            "perplexity": {"path": str(args.perplexity), "sha256": sha256_file(args.perplexity)},
            "fixtures": fixtures,
            "host": {
                "hostname": socket.gethostname(),
                "platform": sys.platform,
            },
        },
        "ppl": [],
        "runs": [],
    }
    write_json(out_dir / "manifest.json", payload["inputs"])

    ok = True
    gpu_blocked = False
    if "ppl" in args.stages:
        for mode in args.modes:
            print(f"[ppl/{mode}]", flush=True)
            try:
                row = run_ppl(args, mode, out_dir)
            except GpuBusy as exc:
                print(f"GPU GUARD: {exc}", file=sys.stderr)
                gpu_blocked = True
                ok = False
                break
            payload["ppl"].append(row)
            if not row.get("ok"):
                ok = False
            print(f"  ok={row.get('ok')} ppl={row.get('ppl')} error={row.get('error', '')}", flush=True)

    if not gpu_blocked and {"retrieval", "coherence"} & args.stages:
        index = 0
        for context in args.contexts:
            for mode in args.modes:
                port = args.port_base + index
                index += 1
                print(f"[{context}/{mode}]", flush=True)
                try:
                    row = run_server_case(
                        args, context, mode, out_dir, fixtures, args.stages, port
                    )
                except GpuBusy as exc:
                    print(f"GPU GUARD: {exc}", file=sys.stderr)
                    gpu_blocked = True
                    ok = False
                    break
                payload["runs"].append(row)
                ret = (row.get("retrieval") or {}).get("scored") or {}
                coh = (row.get("coherence") or {}).get("scored") or {}
                print(
                    f"  ok={row.get('ok')} kv={((row.get('log') or {}).get('kv_total_mib'))} "
                    f"retrieval={ret.get('passed')}/{ret.get('total')} "
                    f"coherence={coh.get('coherent_screen')} error={row.get('error', '')}",
                    flush=True,
                )
                if not row.get("ok"):
                    ok = False
            if gpu_blocked:
                break

    payload["summary"] = {
        "ok": ok,
        "gpu_blocked": gpu_blocked,
        "ppl_rows": len(payload["ppl"]),
        "run_rows": len(payload["runs"]),
    }
    write_json(out_dir / "summary.json", payload)
    (out_dir / "summary.md").write_text(build_summary(args.tag, payload), encoding="utf-8", newline="\n")
    print(f"\nwrote {out_dir / 'summary.md'}")
    if gpu_blocked:
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
