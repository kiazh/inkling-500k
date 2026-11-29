#!/usr/bin/env python3
"""Quality/needle harness for the real 499,995-token War and Peace prompt.

This script is CPU-only for build, verify, self-test, dry-run, and scoring.
It can launch the Rust 500K engine (``rust-engine/target/release/prefill-chain.exe``)
or llama.cpp ``llama-server`` only when ``--i-own-the-gpu`` is passed and no
other GPU owner marker/process is visible.  No 40/50 tok/s claim is made here.

Design in one paragraph
-----------------------
The real prompt is a token-id fixture (``fixtures/prompt-500k.ids``): 499,971
tokens of *War and Peace* (including the trailing blank line) followed by a
24-token summary instruction.  We keep the novel body at exactly 499,971
tokens, splice five fact paragraphs at paragraph boundaries nearest
5/25/50/75/95% of the original 499,995-token prompt, trim the inserted token
count from the tail, and append an 18-question answer block in place of the
summary instruction.  Facts are inserted in token space, so the depths are
exact to the token boundary and the base tokenization does not drift.  The
same procedure is applied to the 128K/32K prefixes for a same-facts baseline.

Scoring is deliberately explicit: numbered answer lines are extracted; each
question carries required token groups, an optional numeric target, and
optional forbidden distractors (with negation-aware handling).  Coherence is a
deterministic screen over a 256-token continuation (word diversity, repeated
6-grams, printable ratio, named-entity coverage for summary prompts), not a
semantic grader.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
DEFAULT_MODEL = ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"
DEFAULT_ENGINE = ROOT / "rust-engine" / "target" / "release" / "prefill-chain.exe"
DEFAULT_LLAMA_SERVER = ROOT / "build" / "llama-b12810-xkv" / "build-vulkan" / "bin" / "llama-server.exe"
QUESTIONS_PATH = FIXTURES / "questions-500k.json"
RESULTS = ROOT / "results" / "raw" / "quality-500k"

TOKENIZER_CANDIDATES = [
    ROOT / "build" / "b12810-vulkan" / "llama-tokenize.exe",
    ROOT / "build" / "llama-b12810-xkv" / "build-vulkan" / "bin" / "llama-tokenize.exe",
    ROOT / "build" / "atomic-vulkan" / "build" / "bin" / "llama-tokenize.exe",
]

CONTEXTS = {
    "500k": {
        "ids": FIXTURES / "prompt-500k.ids",
        "text": FIXTURES / "prompt-500k.txt",
        "out_ids": FIXTURES / "needle-500k.ids",
        "out_text": FIXTURES / "needle-500k.txt",
        "meta": FIXTURES / "needle-500k-meta.json",
        "expected_total": 499995,
        "expected_doc": 499971,
        "chunk": 16384,
        "engine": True,
    },
    "128k": {
        "ids": FIXTURES / "prompt-128k.ids",
        "text": FIXTURES / "prompt-128k.txt",
        "out_ids": FIXTURES / "needle-128k.ids",
        "out_text": FIXTURES / "needle-128k.txt",
        "meta": FIXTURES / "needle-128k-meta.json",
        "expected_total": 129419,
        "expected_doc": 129395,
        "chunk": 16384,
        "engine": False,
    },
    "32k": {
        "ids": FIXTURES / "prompt-32k.ids",
        "text": FIXTURES / "prompt-32k.txt",
        "out_ids": FIXTURES / "needle-32k.ids",
        "out_text": FIXTURES / "needle-32k.txt",
        "meta": FIXTURES / "needle-32k-meta.json",
        "expected_total": 32539,
        "expected_doc": 32515,
        "chunk": 16384,
        "engine": False,
    },
}

N_PREDICT = 256
SUMMARY_MARKER = "Write a detailed, accurate summary"
INSTRUCTION_FALLBACK = (
    "Write a detailed, accurate summary of the document above. Include the main "
    "characters, the setting, and the central events."
)

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
TENS = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
UNITS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ids(path: Path) -> list[int]:
    b = path.read_bytes()
    if len(b) % 4:
        raise SystemExit(f"{path}: size {len(b)} is not a multiple of 4")
    n = len(b) // 4
    return list(struct.unpack(f"<{n}I", b))


def write_ids(path: Path, ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack(f"<{len(ids)}I", *ids))


def parse_ids_text(text: str) -> list[int]:
    """Parse ids from a Python list, a whitespace list, or one-per-line text."""
    text = text.strip()
    if not text:
        return []
    if text.startswith("["):
        return [int(x) for x in re.findall(r"-?\d+", text)]
    return [int(x) for x in re.findall(r"-?\d+", text)]


def parse_engine_decode_ids(log_text: str) -> list[int]:
    """Parse ``decode 12: tok  12345 GPU ...`` lines from the Rust engine."""
    return [int(m.group(1)) for m in re.finditer(r"decode\s+\d+:\s+tok\s+(\d+)", log_text)]


def align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def norm_text(s: str) -> str:
    s = s.lower()
    s = s.replace("-", " ").replace("_", " ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def word_present(norm_candidate: str, term: str) -> bool:
    term = norm_text(term)
    if not term:
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", norm_candidate) is not None


def strip_negated(norm_candidate: str, term: str) -> str:
    """Remove plain negations of ``term`` before a forbidden check.

    This keeps 'green, not red' and '117 rather than 171' from failing a
    distractor rule, while a bare 'red' still fails.
    """
    t = re.escape(norm_text(term))
    pat = r"(?:not|never|no|rather\s+than|instead\s+of|is\s+not|was\s+not)\s+(?:[a-z0-9]+\s+){0,3}" + t
    return re.sub(pat, " ", norm_candidate)


def strip_negated_group(norm_candidate: str, group: list[str]) -> str:
    """Remove a negated multi-term phrase, e.g. 'not the old Kestrel-8'."""
    terms = [re.escape(norm_text(t)) for t in group if norm_text(t)]
    if not terms:
        return norm_candidate
    phrase = r"\s+(?:[a-z0-9]+\s+){0,2}".join(terms)
    pat = r"(?:not|never|no|rather\s+than|instead\s+of|is\s+not|was\s+not)\s+(?:[a-z0-9]+\s+){0,3}" + phrase
    return re.sub(pat, " ", norm_candidate)


def numbers_in(text: str) -> list[int]:
    """Digits plus a small English number-word parser (one..ninety-nine)."""
    s = text.lower().replace("-", " ")
    out = [int(x) for x in re.findall(r"-?\d+", s.replace(",", ""))]
    toks = re.findall(r"[a-z]+", s)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in TENS:
            v = WORD_NUMBERS[t]
            if i + 1 < len(toks) and toks[i + 1] in UNITS:
                v += WORD_NUMBERS[toks[i + 1]]
                i += 1
            out.append(v)
        elif t in WORD_NUMBERS and t not in TENS:
            out.append(WORD_NUMBERS[t])
        i += 1
    return out


# ---------------------------------------------------------------------------
# tokenizer and detokenizer
# ---------------------------------------------------------------------------

class Tokenizer:
    """llama-tokenize.exe wrapper.  CPU-only; no model inference."""

    def __init__(self, exe: Path | None, model: Path):
        self.exe = Path(exe) if exe else find_tokenizer()
        self.model = Path(model)
        if not self.exe.exists():
            raise SystemExit(f"tokenizer not found: {self.exe}")
        if not self.model.exists():
            raise SystemExit(f"model not found: {self.model}")
        self._cache: dict[str, list[int]] = {}

    def encode(self, text: str) -> list[int]:
        key = sha256_text(text)
        if key in self._cache:
            return list(self._cache[key])
        fd, tmp = tempfile.mkstemp(prefix="q500k-", suffix=".txt")
        os.close(fd)
        p = Path(tmp)
        try:
            p.write_text(text, encoding="utf-8", newline="")
            cmd = [str(self.exe), "-m", str(self.model), "-f", str(p), "--ids", "--no-bos", "--log-disable"]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            if r.returncode != 0:
                # Older builds may not know --log-disable.
                cmd = cmd[:-1]
                r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            if r.returncode != 0:
                raise SystemExit(f"tokenizer failed ({r.returncode}): {r.stderr[-1500:]}")
            # Prefer the bracketed id list; fall back to all integers.
            out = r.stdout
            if "[" in out and "]" in out:
                out = out[out.find("["): out.rfind("]") + 1]
            ids = parse_ids_text(out)
            if not ids and text:
                raise SystemExit(f"tokenizer returned no ids for {len(text)} chars: {r.stdout[-500:]}")
            self._cache[key] = ids
            return list(ids)
        finally:
            try:
                p.unlink()
            except OSError:
                pass


class Detokenizer:
    """GGUF vocab -> text, using the repository's detok_inkling byte table."""

    def __init__(self, model: Path):
        sys.path.insert(0, str(ROOT / "scripts"))
        from detok_inkling import load_tokens, BYTE_DEC  # type: ignore
        self._tokens = load_tokens(str(model))
        self._dec = BYTE_DEC
        self._cache: dict[int, str] = {}

    def token(self, i: int) -> str:
        if i not in self._cache:
            s = self._tokens[i] if 0 <= i < len(self._tokens) else f"<|special:{i}|>"
            b = bytes(self._dec.get(ch, ord("?")) for ch in s)
            self._cache[i] = b.decode("utf-8", "replace")
        return self._cache[i]

    def text(self, ids: list[int]) -> str:
        return "".join(self.token(i) for i in ids)


def find_tokenizer() -> Path:
    for p in TOKENIZER_CANDIDATES:
        if p.exists():
            return p
    found = list((ROOT / "build").glob("**/llama-tokenize.exe"))
    if found:
        return found[0]
    raise SystemExit("no llama-tokenize.exe found under build/")


def token_starts(dt: Detokenizer, ids: list[int]) -> tuple[list[int], str]:
    """Return per-token character start offsets and the full text."""
    starts: list[int] = []
    c = 0
    for i in ids:
        starts.append(c)
        c += len(dt.token(i))
    return starts, dt.text(ids)


def split_instruction(ids: list[int], dt: Detokenizer) -> tuple[list[int], list[int], int]:
    """Split the base prompt into novel body and the trailing summary instruction."""
    starts, text = token_starts(dt, ids)
    ch = text.rfind(SUMMARY_MARKER)
    if ch < 0:
        raise SystemExit("summary instruction marker not found in base prompt")
    idx = bisect.bisect_right(starts, ch) - 1
    if idx <= 0 or idx >= len(ids):
        raise SystemExit(f"bad instruction token index {idx}")
    return ids[:idx], ids[idx:], idx


def paragraph_token_indices(ids: list[int], dt: Detokenizer) -> list[int]:
    """Token indices that begin a paragraph (first token after a blank line)."""
    starts, text = token_starts(dt, ids)
    out: list[int] = []
    pos = 0
    while True:
        p = text.find("\n\n", pos)
        if p < 0:
            break
        idx = bisect.bisect_left(starts, p + 2)
        if 0 < idx < len(ids):
            if not out or out[-1] != idx:
                out.append(idx)
        pos = p + 2
    return out


def nearest_paragraph(paras: list[int], want: int, max_delta: int = 3000) -> int | None:
    if not paras:
        return None
    i = bisect.bisect_left(paras, want)
    cand: list[int] = []
    if i < len(paras):
        cand.append(paras[i])
    if i > 0:
        cand.append(paras[i - 1])
    if not cand:
        return None
    best = min(cand, key=lambda p: (abs(p - want), p < want))
    if abs(best - want) > max_delta:
        return None
    return best


# ---------------------------------------------------------------------------
# fixture build
# ---------------------------------------------------------------------------

@dataclass
class FactPlacement:
    id: str
    target_depth: float
    target_token: int
    insert_token: int
    block_tokens: int
    measured_depth: float
    text: str
    sha256: str


@dataclass
class BuildResult:
    context: str
    source: str
    source_sha256: str
    base_prompt_tokens: int
    base_document_tokens: int
    document_tokens: int
    probe_tokens: int
    suffix_tokens: int
    max_keys: int
    llama_ctx: int
    facts: list[FactPlacement] = field(default_factory=list)
    probe_sha256: str = ""
    suffix_sha256: str = ""


def load_questions(path: Path = QUESTIONS_PATH) -> dict:
    if not path.exists():
        raise SystemExit(f"question bank not found: {path}")
    q = json.loads(path.read_text(encoding="utf-8"))
    if q.get("schema") != "inkling-quality-needle-v1":
        raise SystemExit(f"{path}: unexpected schema {q.get('schema')!r}")
    facts = q.get("fact_blocks", [])
    questions = q.get("questions", [])
    if not (10 <= len(questions) <= 20):
        raise SystemExit(f"{path}: need 10-20 questions, found {len(questions)}")
    depths = sorted(round(float(f["depth"]), 4) for f in facts)
    if depths != [0.05, 0.25, 0.5, 0.75, 0.95]:
        raise SystemExit(f"{path}: fact depths must be 5/25/50/75/95%, found {depths}")
    ids = [x["id"] for x in questions]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path}: duplicate question ids")
    return q


def build_question_suffix(qdoc: dict) -> str:
    header = qdoc["question_prompt"]["header"].strip()
    footer = qdoc["question_prompt"]["footer"].strip()
    lines = [f"{i}. {q['question'].strip()}" for i, q in enumerate(qdoc["questions"], 1)]
    return "\n\n" + header + "\n" + "\n".join(lines) + "\n\n" + footer + "\n"


def load_base_ids(ctx: str, tok: Tokenizer) -> tuple[list[int], str, str]:
    spec = CONTEXTS[ctx]
    ids_path = Path(spec["ids"])
    text_path = Path(spec["text"])
    if ids_path.exists():
        ids = read_ids(ids_path)
        return ids, str(ids_path.relative_to(ROOT)), sha256_file(ids_path)
    if text_path.exists():
        text = text_path.read_text(encoding="utf-8")
        ids = tok.encode(text)
        return ids, str(text_path.relative_to(ROOT)), sha256_file(text_path)
    raise SystemExit(f"neither {ids_path} nor {text_path} exists")


def build_context(ctx: str, qdoc: dict, tok: Tokenizer, dt: Detokenizer, force: bool = False) -> BuildResult:
    spec = CONTEXTS[ctx]
    if Path(spec["meta"]).exists() and not force:
        # Still rebuild if the source hash or question hash changed.
        meta = json.loads(Path(spec["meta"]).read_text(encoding="utf-8"))
        if meta.get("questions_sha256") == sha256_file(QUESTIONS_PATH) and Path(spec["out_ids"]).exists():
            return BuildResult(
                context=ctx,
                source=meta["source"],
                source_sha256=meta["source_sha256"],
                base_prompt_tokens=meta["base_prompt_tokens"],
                base_document_tokens=meta["base_document_tokens"],
                document_tokens=meta["document_tokens"],
                probe_tokens=meta["probe_tokens"],
                suffix_tokens=meta["suffix_tokens"],
                max_keys=meta["max_keys"],
                llama_ctx=meta["llama_ctx"],
                facts=[FactPlacement(**f) for f in meta["facts"]],
                probe_sha256=meta["probe_sha256"],
                suffix_sha256=meta["suffix_sha256"],
            )

    base_ids, source, source_sha = load_base_ids(ctx, tok)
    base_total = len(base_ids)
    if base_total != spec["expected_total"]:
        raise SystemExit(f"{ctx}: base prompt has {base_total} tokens, expected {spec['expected_total']}")
    doc_ids, _instruction_ids, _marker_idx = split_instruction(base_ids, dt)
    base_doc = len(doc_ids)
    if base_doc != spec["expected_doc"]:
        raise SystemExit(f"{ctx}: document body has {base_doc} tokens, expected {spec['expected_doc']}")

    paras = paragraph_token_indices(doc_ids, dt)
    suffix_text = build_question_suffix(qdoc)
    suffix_ids = tok.encode(suffix_text)

    placements: list[FactPlacement] = []
    blocks: list[tuple[int, list[int]]] = []
    prior = 0
    prev_base = -1
    for fb in qdoc["fact_blocks"]:
        target = int(round(float(fb["depth"]) * base_total))
        want = target - prior
        pos = nearest_paragraph(paras, want)
        block_text = fb["text"].rstrip() + "\n\n"
        lead_tokens = 0
        if pos is None:
            pos = max(0, min(want, base_doc - 1))
            block_text = "\n\n" + block_text
            lead_tokens = len(tok.encode("\n\n"))
        if pos <= prev_base:
            # Keep order; move to the next paragraph after the previous insertion.
            j = bisect.bisect_right(paras, prev_base)
            if j >= len(paras):
                raise SystemExit(f"{ctx}: no paragraph left for {fb['id']}")
            pos = paras[j]
        block = tok.encode(block_text)
        final_start = pos + prior + lead_tokens
        placements.append(FactPlacement(
            id=fb["id"],
            target_depth=float(fb["depth"]),
            target_token=target,
            insert_token=final_start,
            block_tokens=len(block),
            measured_depth=final_start / base_total,
            text=fb["text"].strip(),
            sha256=sha256_text(fb["text"].strip()),
        ))
        blocks.append((pos, block))
        prior += len(block)
        prev_base = pos

    # Merge base document with inserted blocks, preserving base order.
    merged: list[int] = []
    cursor = 0
    for pos, block in blocks:
        if pos < cursor:
            raise SystemExit(f"{ctx}: overlapping insertion at {pos}")
        merged.extend(doc_ids[cursor:pos])
        merged.extend(block)
        cursor = pos
    merged.extend(doc_ids[cursor:])

    if len(merged) != base_doc + prior:
        raise SystemExit(f"{ctx}: merge length {len(merged)} != {base_doc}+{prior}")
    # Keep the document at its original token length by trimming the tail.
    if prior > base_doc:
        raise SystemExit(f"{ctx}: inserted {prior} tokens into a {base_doc}-token document")
    final_doc = merged[:base_doc]
    if placements and placements[-1].insert_token + placements[-1].block_tokens > len(final_doc):
        raise SystemExit(f"{ctx}: last fact was truncated by the tail trim")

    probe = final_doc + suffix_ids
    max_keys = align_up(len(probe) + N_PREDICT + 64, 256)
    llama_ctx = align_up(len(probe) + N_PREDICT, 256)

    Path(spec["out_ids"]).parent.mkdir(parents=True, exist_ok=True)
    write_ids(Path(spec["out_ids"]), probe)
    Path(spec["out_text"]).write_text(dt.text(probe), encoding="utf-8", newline="")

    result = BuildResult(
        context=ctx,
        source=source,
        source_sha256=source_sha,
        base_prompt_tokens=base_total,
        base_document_tokens=base_doc,
        document_tokens=len(final_doc),
        probe_tokens=len(probe),
        suffix_tokens=len(suffix_ids),
        max_keys=max_keys,
        llama_ctx=llama_ctx,
        facts=placements,
        probe_sha256=sha256_file(Path(spec["out_ids"])),
        suffix_sha256=sha256_text(suffix_text),
    )

    meta = {
        "schema": "inkling-quality-needle-meta-v1",
        "built_at": now_iso(),
        "context": ctx,
        "source": result.source,
        "source_sha256": result.source_sha256,
        "base_prompt_tokens": result.base_prompt_tokens,
        "base_document_tokens": result.base_document_tokens,
        "document_tokens": result.document_tokens,
        "probe_tokens": result.probe_tokens,
        "suffix_tokens": result.suffix_tokens,
        "n_predict": N_PREDICT,
        "max_keys": result.max_keys,
        "llama_ctx": result.llama_ctx,
        "depth_denominator": base_total,
        "depths": [0.05, 0.25, 0.5, 0.75, 0.95],
        "facts": [p.__dict__ for p in result.facts],
        "probe_sha256": result.probe_sha256,
        "suffix_sha256": result.suffix_sha256,
        "questions_sha256": sha256_file(QUESTIONS_PATH),
        "probe_ids": str(Path(spec["out_ids"]).relative_to(ROOT)),
        "probe_text": str(Path(spec["out_text"]).relative_to(ROOT)),
        "notes": [
            "Facts are inserted at paragraph boundaries in token space; tail tokens equal to the inserted count are removed.",
            "Depth denominator is the original prompt token count, not the trimmed body.",
            "The summary instruction is replaced by the numbered-question suffix for retrieval probes.",
        ],
    }
    Path(spec["meta"]).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return result


def build_coherence_fixtures(qdoc: dict, tok: Tokenizer, dt: Detokenizer, force: bool = False) -> list[dict]:
    """Build summary / summary-facts / continue-facts prompt ids for 500K.

    summary        : the untouched real prompt (499,995 ids).
    summary-facts  : the retrieval document (facts, 499,970 ids) + summary instruction.
    continue-facts : the retrieval document + a continuation instruction.
    """
    spec = CONTEXTS["500k"]
    base_ids = read_ids(Path(spec["ids"]))
    _doc_ids, _instruction_ids, _ = split_instruction(base_ids, dt)
    needle_ids = read_ids(Path(spec["out_ids"]))
    needle_meta = json.loads(Path(spec["meta"]).read_text(encoding="utf-8"))
    needle_doc = needle_ids[: needle_meta["document_tokens"]]

    out: list[dict] = []
    variants = []
    variants.append(("summary", base_ids, "untouched real prompt"))
    for cp in qdoc["coherence"]["prompts"]:
        if cp["id"] == "summary":
            continue
        if cp["id"] == "summary-facts":
            body = needle_doc
        elif cp["id"] == "continue-facts":
            body = needle_doc
        else:
            continue
        inst = "\n\n" + cp["instruction"].strip() + "\n"
        body_ids = body + tok.encode(inst)
        variants.append((cp["id"], body_ids, cp["instruction"].strip()))

    for vid, ids, note in variants:
        p_ids = FIXTURES / f"coherence-500k-{vid}.ids"
        p_txt = FIXTURES / f"coherence-500k-{vid}.txt"
        if p_ids.exists() and not force:
            out.append({"id": vid, "ids": str(p_ids.relative_to(ROOT)), "tokens": len(read_ids(p_ids)), "note": note})
            continue
        write_ids(p_ids, ids)
        p_txt.write_text(dt.text(ids), encoding="utf-8", newline="")
        out.append({
            "id": vid,
            "ids": str(p_ids.relative_to(ROOT)),
            "text": str(p_txt.relative_to(ROOT)),
            "tokens": len(ids),
            "sha256": sha256_file(p_ids),
            "note": note,
        })
    return out


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------

def verify_context(ctx: str, dt: Detokenizer) -> list[str]:
    spec = CONTEXTS[ctx]
    meta_path = Path(spec["meta"])
    ids_path = Path(spec["out_ids"])
    problems: list[str] = []
    if not meta_path.exists() or not ids_path.exists():
        return [f"{ctx}: fixture missing ({meta_path} / {ids_path})"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ids = read_ids(ids_path)
    if len(ids) != meta["probe_tokens"]:
        problems.append(f"{ctx}: ids {len(ids)} != meta probe_tokens {meta['probe_tokens']}")
    if sha256_file(ids_path) != meta["probe_sha256"]:
        problems.append(f"{ctx}: probe sha mismatch")
    if meta["probe_tokens"] + N_PREDICT > meta["max_keys"]:
        problems.append(f"{ctx}: probe+decode exceeds max_keys")
    if meta["document_tokens"] != meta["base_document_tokens"]:
        problems.append(f"{ctx}: document length drifted")
    if meta["probe_tokens"] != meta["document_tokens"] + meta["suffix_tokens"]:
        problems.append(f"{ctx}: probe != document + suffix")
    suffix = dt.text(ids[-meta["suffix_tokens"]:])
    if "Answers:" not in suffix:
        problems.append(f"{ctx}: question suffix footer missing")
    qdoc = load_questions()
    for q in qdoc["questions"]:
        if q["question"] not in suffix:
            problems.append(f"{ctx}/{q['id']}: question text missing from suffix")
    for f in meta["facts"]:
        if abs(f["measured_depth"] - f["target_depth"]) > 0.002:
            problems.append(f"{ctx}/{f['id']}: depth {f['measured_depth']:.4f} vs {f['target_depth']:.4f}")
        marker = f["text"][:24]
        window = dt.text(ids[max(0, f["insert_token"] - 2): f["insert_token"] + 40])
        if marker[:18].lower() not in window.lower():
            problems.append(f"{ctx}/{f['id']}: fact marker not found at insert token")
    # Every question must map to a fact depth that exists.
    for q in qdoc["questions"]:
        for d in q.get("depths", []):
            if abs(d - round(d * 20) / 20) > 1e-9:
                problems.append(f"{ctx}/{q['id']}: non-grid depth {d}")
    return problems


# ---------------------------------------------------------------------------
# retrieval scoring
# ---------------------------------------------------------------------------

def extract_answer_segments(text: str, n_questions: int) -> dict[int, str]:
    """Extract numbered answer segments; continuation lines belong to the last number."""
    segs: dict[int, list[str]] = {}
    current: int | None = None
    for line in text.splitlines():
        m = re.match(r"^\s*(?:q\s*)?(\d{1,2})\s*[\.\):\-]\s*(.*)$", line, re.IGNORECASE)
        if m:
            num = int(m.group(1))
            if 1 <= num <= n_questions:
                current = num
                segs.setdefault(num, []).append(m.group(2))
                continue
        if current is not None and line.strip():
            segs[current].append(line.strip())
    return {k: " ".join(v).strip() for k, v in segs.items() if " ".join(v).strip()}


def group_present(norm_candidate: str, group: list[str]) -> bool:
    return all(word_present(norm_candidate, term) for term in group)


def score_one(q: dict, candidate: str, source: str) -> dict:
    norm = norm_text(candidate)
    match = q.get("match", {})
    missing: list[str] = []
    forbidden_hits: list[str] = []
    numeric_ok = True

    if "numeric" in match:
        target = int(match["numeric"])
        nums = numbers_in(candidate)
        numeric_ok = target in nums
        if not numeric_ok:
            missing.append(f"number:{target}")
    for group in match.get("required", []):
        if not group_present(norm, group):
            missing.append("+".join(group))
    required_any = match.get("required_any", [])
    if required_any and not any(group_present(norm, group) for group in required_any):
        missing.append("|".join("+".join(g) for g in required_any))
    for group in match.get("forbidden", []):
        # Strip a plain negation of the whole group before checking.
        cleaned = strip_negated_group(norm, group)
        if group_present(cleaned, group):
            forbidden_hits.append("+".join(group))
    for num in match.get("forbidden_numbers", []):
        cleaned = strip_negated(norm, str(num))
        if int(num) in numbers_in(cleaned):
            forbidden_hits.append(str(num))

    passed = bool(candidate.strip()) and numeric_ok and not missing and not forbidden_hits
    return {
        "id": q["id"],
        "category": q["category"],
        "depths": q.get("depths", []),
        "question": q["question"],
        "expected": q["answer"],
        "candidate": candidate.strip(),
        "source": source,
        "pass": passed,
        "missing": missing,
        "forbidden_hits": forbidden_hits,
    }


def score_retrieval(text: str, qdoc: dict) -> dict:
    questions = qdoc["questions"]
    segs = extract_answer_segments(text, len(questions))
    fallback = not bool(segs)
    items = []
    for i, q in enumerate(questions, 1):
        if fallback:
            cand = text
            src = "fallback"
        else:
            cand = segs.get(i, "")
            src = "numbered"
        items.append(score_one(q, cand, src))

    passed = sum(1 for x in items if x["pass"])
    passed_strict = 0 if fallback else passed
    total = len(items)
    syn = [x for x in items if x["category"] != "document"]
    passed_syn = sum(1 for x in syn if x["pass"])
    passed_syn_strict = 0 if fallback else passed_syn
    by_cat: dict[str, dict] = {}
    for x in items:
        d = by_cat.setdefault(x["category"], {"pass": 0, "total": 0})
        d["total"] += 1
        d["pass"] += int(x["pass"])
    by_depth: dict[str, dict] = {}
    for depth in [0.05, 0.25, 0.5, 0.75, 0.95]:
        key = f"{int(depth*100):02d}%"
        by_depth[key] = {"pass": 0, "total": 0}
    for x in items:
        for depth in x["depths"]:
            key = f"{int(depth*100):02d}%"
            by_depth[key]["total"] += 1
            by_depth[key]["pass"] += int(x["pass"])

    return {
        "n_generated_tokens": None,
        "text_sha256": sha256_text(text),
        "text": text,
        "numbered_segments": len(segs),
        "fallback_used": fallback,
        "passed": passed,
        "total": total,
        "pass_rate": passed / total if total else 0.0,
        "passed_strict": passed_strict,
        "pass_rate_strict": passed_strict / total if total else 0.0,
        "passed_synthetic": passed_syn,
        "total_synthetic": len(syn),
        "passed_synthetic_strict": passed_syn_strict,
        "by_category": by_cat,
        "by_depth": by_depth,
        "items": items,
    }


def retrieval_markdown(result: dict, tag: str, probe_meta: dict | None) -> str:
    lines = []
    lines.append(f"# Retrieval: {tag}\n")
    if probe_meta:
        lines.append(f"Probe: `{probe_meta.get('probe_ids')}`; document {probe_meta.get('document_tokens')} tokens; "
                     f"probe {probe_meta.get('probe_tokens')} tokens; n_predict {probe_meta.get('n_predict')}.\n")
    lines.append(f"**Passed {result['passed']}/{result['total']}** "
                 f"({result['pass_rate']*100:.1f}%). "
                 f"Strict numbered-only: **{result['passed_strict']}/{result['total']}** "
                 f"({result['pass_rate_strict']*100:.1f}%). "
                 f"Synthetic-fact only: **{result['passed_synthetic']}/{result['total_synthetic']}** "
                 f"(strict {result['passed_synthetic_strict']}/{result['total_synthetic']}). "
                 f"Numbered segments: {result['numbered_segments']}; fallback: {result['fallback_used']}.\n")
    lines.append("| Category | Pass | Total |")
    lines.append("|---|---:|---:|")
    for cat, d in sorted(result["by_category"].items()):
        lines.append(f"| {cat} | {d['pass']} | {d['total']} |")
    lines.append("\n| Depth | Pass | Total |")
    lines.append("|---|---:|---:|")
    for dep, d in result["by_depth"].items():
        lines.append(f"| {dep} | {d['pass']} | {d['total']} |")
    lines.append("\n| ID | Cat | Depth | Pass | Candidate |")
    lines.append("|---|---|---|---|---|")
    for x in result["items"]:
        cand = x["candidate"].replace("|", "/").replace("\n", " ")
        if len(cand) > 100:
            cand = cand[:97] + "..."
        dep = ",".join(f"{int(d*100)}%" for d in x["depths"]) or "doc"
        lines.append(f"| {x['id']} | {x['category']} | {dep} | {'PASS' if x['pass'] else 'FAIL'} | {cand} |")
    lines.append("\nFailed items and why:\n")
    any_fail = False
    for x in result["items"]:
        if not x["pass"]:
            any_fail = True
            lines.append(f"- `{x['id']}` missing={x['missing']} forbidden={x['forbidden_hits']} "
                         f"expected={x['expected']!r} candidate={x['candidate']!r}")
    if not any_fail:
        lines.append("- none")
    lines.append("\nThis is a deterministic term/number screen, not a semantic grader. "
                 "Read the candidate text before drawing a conclusion.\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# coherence scoring
# ---------------------------------------------------------------------------

def score_coherence(text: str, prompt: dict, thresholds: dict) -> dict:
    words = re.findall(r"[A-Za-z']+", text)
    n_words = len(words)
    uniq = len({w.lower() for w in words}) / n_words if n_words else 0.0
    toks = re.findall(r"[a-z0-9']+", text.lower())
    grams = [tuple(toks[i:i + 6]) for i in range(max(0, len(toks) - 5))]
    gcount = collections.Counter(grams)
    max_rep = max(gcount.values()) if gcount else 0
    distinct_gram_ratio = len(gcount) / len(grams) if grams else 0.0
    nonprint = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t") / max(1, len(text))
    ascii_ratio = sum(1 for ch in text if ord(ch) < 128) / max(1, len(text))
    expected = prompt.get("expected_entities", [])
    found = sorted({e for e in expected if re.search(r"\b" + re.escape(e) + r"\b", text, re.IGNORECASE)})

    reasons: list[str] = []
    if n_words < thresholds["min_words_fail"]:
        reasons.append(f"too few words ({n_words})")
    if uniq < thresholds["min_unique_word_ratio_fail"]:
        reasons.append(f"low unique-word ratio ({uniq:.3f})")
    if max_rep > thresholds["max_6gram_repeats_fail"]:
        reasons.append(f"repeated 6-gram ({max_rep}x)")
    if nonprint > thresholds["max_nonprintable_ratio_fail"]:
        reasons.append(f"nonprintable ratio ({nonprint:.3f})")
    if reasons:
        verdict = "FAIL"
    else:
        weak: list[str] = []
        if n_words < thresholds["min_words_pass"]:
            weak.append(f"short ({n_words} words)")
        if uniq < thresholds["min_unique_word_ratio_pass"]:
            weak.append(f"unique-word ratio {uniq:.3f}")
        if max_rep > thresholds["max_6gram_repeats_pass"]:
            weak.append(f"6-gram repeated {max_rep}x")
        if prompt.get("kind") == "summary" and len(found) < thresholds["min_named_entities_summary"]:
            weak.append(f"named entities {len(found)}")
        verdict = "WEAK" if weak else "PASS"
        reasons = weak

    return {
        "prompt_id": prompt["id"],
        "kind": prompt.get("kind"),
        "n_words": n_words,
        "unique_word_ratio": uniq,
        "max_6gram_repeats": max_rep,
        "distinct_6gram_ratio": distinct_gram_ratio,
        "nonprintable_ratio": nonprint,
        "ascii_ratio": ascii_ratio,
        "named_entities": found,
        "named_entity_coverage": len(found) / len(expected) if expected else None,
        "verdict": verdict,
        "reasons": reasons,
        "text": text,
        "text_sha256": sha256_text(text),
    }


def coherence_markdown(result: dict, tag: str) -> str:
    lines = [
        f"# Coherence: {tag}\n",
        f"Prompt: `{result['prompt_id']}` ({result.get('kind')}). "
        f"**{result['verdict']}** — {', '.join(result['reasons']) if result['reasons'] else 'no screen flags'}.\n",
        "| Metric | Value |",
        "|---|---:|",
        f"| words | {result['n_words']} |",
        f"| unique-word ratio | {result['unique_word_ratio']:.3f} |",
        f"| max repeated 6-gram | {result['max_6gram_repeats']} |",
        f"| distinct 6-gram ratio | {result['distinct_6gram_ratio']:.3f} |",
        f"| nonprintable ratio | {result['nonprintable_ratio']:.4f} |",
        f"| ASCII ratio | {result['ascii_ratio']:.3f} |",
        f"| named entities | {', '.join(result['named_entities']) or 'none'} |",
        "",
        "## Continuation\n",
        "```text",
        result["text"].strip(),
        "```",
        "",
        "The verdict is a deterministic screen for empty, degenerate, or repetitive output; "
        "it is not a semantic coherence score. Read the text.\n",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# engine / llama runners (GPU guarded)
# ---------------------------------------------------------------------------

def gpu_busy() -> tuple[list[str], list[str]]:
    markers = sorted(p.name for p in ROOT.glob(".gpu-owner-*"))
    procs: list[str] = []
    pats = ["llama-server", "llama-cli", "llama-perplexity", "prefill-chain", "vk-bench", "strata"]
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist"], capture_output=True, text=True, errors="replace").stdout.lower()
        else:
            out = subprocess.run(["ps", "-eo", "comm="], capture_output=True, text=True, errors="replace").stdout.lower()
        for p in pats:
            if p in out:
                procs.append(p)
    except Exception:
        pass
    return markers, procs


def require_gpu_ownership(args: argparse.Namespace) -> None:
    if not getattr(args, "i_own_the_gpu", False):
        raise SystemExit("GPU launch refused: pass --i-own-the-gpu only when you own the card. "
                         "Build/self-test/dry-run/score are CPU-only.")
    markers, procs = gpu_busy()
    if (markers or procs) and not getattr(args, "force", False):
        raise SystemExit(f"GPU launch refused: owner markers={markers} processes={procs}. "
                         "Wait for the current owner, or pass --force if you have confirmed it is stale.")


def engine_sha(path: Path) -> str:
    return sha256_file(path) if path.exists() else "missing"


def run_subprocess_logged(cmd: list[str], cwd: Path, out_path: Path, err_path: Path,
                          timeout: float) -> tuple[int, float, str | None]:
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8", errors="replace") as fo, \
         open(err_path, "w", encoding="utf-8", errors="replace") as fe:
        try:
            p = subprocess.run(cmd, cwd=str(cwd), stdout=fo, stderr=fe, timeout=timeout)
            return p.returncode, time.time() - t0, None
        except subprocess.TimeoutExpired:
            return -9, time.time() - t0, f"timeout after {timeout:.0f}s"
        except FileNotFoundError as e:
            return -2, time.time() - t0, str(e)


def command_for_context(ctx: str, token_count: int, max_keys: int, ids_path: Path,
                        engine: Path, model: Path, mode: str,
                        temp: float, top_p: float) -> list[str]:
    """mode: prefill | decode."""
    sctx = str(token_count)
    smax = str(max_keys)
    chunk = str(CONTEXTS[ctx]["chunk"])
    tag = f"c{(token_count + CONTEXTS[ctx]['chunk'] - 1) // CONTEXTS[ctx]['chunk'] - 1}"
    cmd = [
        str(engine), str(model), "--layers", "24", "--visits48",
        "--chunk", chunk, "--ctx", sctx, "--max-keys", smax,
        "--ids", str(ids_path),
    ]
    if mode == "prefill":
        cmd += ["--ckpt-every", "999", "--no-validate"]
    elif mode == "decode":
        cmd += ["--decode", str(N_PREDICT), "--ckpt-tag", tag,
                "--temp", f"{temp:g}", "--top-p", f"{top_p:g}", "--no-validate"]
    else:
        raise ValueError(mode)
    return cmd


def checkpoint_dir(cwd: Path) -> Path:
    # The engine writes relative to its working directory as ..\results\raw\prefill-chain.
    return cwd / "results" / "raw" / "prefill-chain"


def checkpoint_marker(cwd: Path) -> Path:
    return cwd / "checkpoint.json"


def checkpoint_present(cwd: Path, token_count: int, ctx: str, probe_sha: str) -> bool:
    chunk = CONTEXTS[ctx]["chunk"]
    tag = f"c{(token_count + chunk - 1) // chunk - 1}"
    d = checkpoint_dir(cwd)
    # The engine writes 24 physical slots, 20 extra core slots (11/17 share),
    # and two shared-history files.  Slots 44-47 are not written.
    needed = [d / f"kv48-{tag}-s{i:02}.bin" for i in range(44)]
    needed += [d / f"kv48-{tag}-sh11.bin", d / f"kv48-{tag}-sh17.bin"]
    if not all(p.exists() for p in needed):
        return False
    marker = checkpoint_marker(cwd)
    if not marker.exists():
        return False
    try:
        m = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:
        return False
    return m.get("probe_sha256") == probe_sha and int(m.get("token_count", -1)) == token_count


def run_engine(args: argparse.Namespace) -> int:
    require_gpu_ownership(args)
    ctx = args.context
    if not CONTEXTS[ctx]["engine"]:
        raise SystemExit("the Rust 500K engine path is for --context 500k; use --llama for 32k/128k")
    spec = CONTEXTS[ctx]
    meta_path = Path(spec["meta"])
    if not meta_path.exists():
        raise SystemExit(f"missing {meta_path}; run build first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    engine = Path(args.engine)
    model = Path(args.model)
    if not engine.exists():
        raise SystemExit(f"engine not found: {engine}")
    if not model.exists():
        raise SystemExit(f"model not found: {model}")

    prompt_id = args.prompt
    if prompt_id == "retrieval":
        ids_path = Path(spec["out_ids"])
        token_count = int(meta["probe_tokens"])
        max_keys = int(meta["max_keys"])
        probe_sha = meta["probe_sha256"]
        temp, top_p = 0.01, 1.0
    else:
        ids_path = FIXTURES / f"coherence-500k-{prompt_id}.ids"
        if not ids_path.exists():
            raise SystemExit(f"missing {ids_path}; run build --coherence")
        token_count = len(read_ids(ids_path))
        max_keys = align_up(token_count + N_PREDICT + 64, 256)
        probe_sha = sha256_file(ids_path)
        temp, top_p = 1.0, 0.9

    tag = args.tag or time.strftime("run-%Y%m%d-%H%M%S")
    run_dir = RESULTS / tag / prompt_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cwd = run_dir / "engine-cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    checkpoint_dir(cwd).mkdir(parents=True, exist_ok=True)

    free = shutil.disk_usage(cwd).free
    if free < 8 * (1 << 30):
        raise SystemExit(f"need >=8 GiB free for the 2.6 GB checkpoint, have {free/2**30:.1f} GiB")

    record = {
        "tag": tag,
        "created_at": now_iso(),
        "context": ctx,
        "prompt": prompt_id,
        "probe": str(ids_path),
        "probe_sha256": probe_sha,
        "probe_tokens": token_count,
        "max_keys": max_keys,
        "n_predict": N_PREDICT,
        "temperature": temp,
        "top_p": top_p,
        "engine": str(engine),
        "engine_sha256": engine_sha(engine),
        "model": str(model),
        "commands": {},
        "stages": {},
    }

    prefill_cmd = command_for_context(ctx, token_count, max_keys, ids_path, engine, model, "prefill", temp, top_p)
    decode_cmd = command_for_context(ctx, token_count, max_keys, ids_path, engine, model, "decode", temp, top_p)
    record["commands"]["prefill"] = prefill_cmd
    record["commands"]["decode"] = decode_cmd

    stage = args.stage
    rc = 0
    prefix = prompt_id
    if stage in ("all", "prefill"):
        if checkpoint_present(cwd, token_count, ctx, probe_sha) and not args.force:
            print(f"[prefill] checkpoint already present under {checkpoint_dir(cwd)}; skipping")
            record["stages"]["prefill"] = {"skipped": "checkpoint present"}
        else:
            print(f"[prefill:{prefix}] {token_count} tokens; log {run_dir/(prefix+'.prefill.stdout.log')}")
            rc, secs, err = run_subprocess_logged(
                prefill_cmd, cwd,
                run_dir / f"{prefix}.prefill.stdout.log",
                run_dir / f"{prefix}.prefill.stderr.log",
                args.prefill_timeout,
            )
            record["stages"]["prefill"] = {"rc": rc, "seconds": secs, "error": err}
            print(f"[prefill:{prefix}] rc={rc} {secs/60:.1f} min {err or ''}")
            if rc != 0:
                (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                return 2
            checkpoint_marker(cwd).write_text(json.dumps({
                "probe_sha256": probe_sha,
                "token_count": token_count,
                "max_keys": max_keys,
                "prompt": prompt_id,
                "written_at": now_iso(),
            }, indent=2) + "\n", encoding="utf-8")

    if stage in ("all", "decode"):
        if not checkpoint_present(cwd, token_count, ctx, probe_sha):
            raise SystemExit(f"no checkpoint under {checkpoint_dir(cwd)}; run --stage prefill first")
        print(f"[decode:{prefix}] {N_PREDICT} tokens; log {run_dir/(prefix+'.decode.stdout.log')}")
        rc, secs, err = run_subprocess_logged(
            decode_cmd, cwd,
            run_dir / f"{prefix}.decode.stdout.log",
            run_dir / f"{prefix}.decode.stderr.log",
            args.decode_timeout,
        )
        record["stages"]["decode"] = {"rc": rc, "seconds": secs, "error": err}
        print(f"[decode:{prefix}] rc={rc} {secs/60:.1f} min {err or ''}")
        log = (run_dir / f"{prefix}.decode.stdout.log").read_text(encoding="utf-8", errors="replace")
        ids = parse_engine_decode_ids(log)
        if ids:
            (run_dir / f"{prefix}.ids.txt").write_text("\n".join(map(str, ids)) + "\n", encoding="utf-8")
            text = Detokenizer(model).text(ids)
            (run_dir / f"{prefix}.txt").write_text(text, encoding="utf-8")
            qdoc = load_questions()
            if prompt_id == "retrieval":
                result = score_retrieval(text, qdoc)
                result["n_generated_tokens"] = len(ids)
                (run_dir / f"{prefix}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                (run_dir / "summary.md").write_text(retrieval_markdown(result, tag, meta), encoding="utf-8")
                print(f"[score] retrieval {result['passed']}/{result['total']}")
            else:
                cp = next(c for c in qdoc["coherence"]["prompts"] if c["id"] == prompt_id)
                result = score_coherence(text, cp, qdoc["coherence"]["thresholds"])
                result["n_generated_tokens"] = len(ids)
                (run_dir / f"{prefix}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                (run_dir / "summary.md").write_text(coherence_markdown(result, tag), encoding="utf-8")
                print(f"[score] coherence {prompt_id}: {result['verdict']}")
        else:
            print("[decode] no token ids parsed from log")
            rc = rc or 3

    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0 if rc == 0 else 2


def llama_context_for(ctx: str) -> tuple[int, int]:
    meta = json.loads(Path(CONTEXTS[ctx]["meta"]).read_text(encoding="utf-8"))
    ncmoe = 0 if ctx == "32k" else 6
    return int(meta["llama_ctx"]), ncmoe


def post_json(url: str, payload: dict, timeout: float) -> dict:
    import urllib.request
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_llama(args: argparse.Namespace) -> int:
    require_gpu_ownership(args)
    ctx = args.context
    if ctx == "500k":
        raise SystemExit("llama.cpp cannot fit the 500K prompt; use the Rust engine for 500k")
    spec = CONTEXTS[ctx]
    meta_path = Path(spec["meta"])
    if not meta_path.exists():
        raise SystemExit(f"missing {meta_path}; run build first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    server = Path(args.llama_server)
    model = Path(args.model)
    if not server.exists():
        raise SystemExit(f"llama-server not found: {server}")
    nctx, ncmoe = llama_context_for(ctx)
    if args.n_cpu_moe is not None:
        ncmoe = args.n_cpu_moe
    prompt_id = args.prompt
    if prompt_id != "retrieval":
        # The coherence prompt fixtures are the 500K document; using them on
        # a 32K/128K server would silently truncate.  Keep coherence on 500K.
        raise SystemExit("coherence prompts are 500K-only in this harness; "
                         "use --prompt retrieval for the 32K/128K baseline")
    if prompt_id == "retrieval":
        prompt_text = Path(spec["out_text"]).read_text(encoding="utf-8")
        prompt_kind = "retrieval"
    else:
        p = FIXTURES / f"coherence-500k-{prompt_id}.txt"
        if not p.exists():
            raise SystemExit(f"missing coherence prompt {p}; run build --coherence")
        prompt_text = p.read_text(encoding="utf-8")
        prompt_kind = "coherence"

    tag = args.tag or time.strftime("llama-%Y%m%d-%H%M%S")
    run_dir = RESULTS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    port = args.port
    server_cmd = [
        str(server), "-m", str(model), "-c", str(nctx), "-ngl", "99", "-fa", "on",
        "-ctk", "q4_0", "-ctv", "q4_0", "-b", "2048", "-ub", "256",
        "--n-cpu-moe", str(ncmoe), "-np", "1", "--no-context-shift",
        "--host", "127.0.0.1", "--port", str(port), "-lv", "2",
    ]
    out_path = run_dir / f"{prompt_id}.server.stdout.log"
    err_path = run_dir / f"{prompt_id}.server.stderr.log"
    print(f"[llama] starting {server.name} ctx={nctx} ncmoe={ncmoe} port={port}")
    with open(out_path, "w", encoding="utf-8", errors="replace") as fo, \
         open(err_path, "w", encoding="utf-8", errors="replace") as fe:
        proc = subprocess.Popen(server_cmd, cwd=str(ROOT), stdout=fo, stderr=fe)
        try:
            ready = False
            t0 = time.time()
            import urllib.request
            while time.time() - t0 < args.startup_timeout:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                        if json.loads(r.read().decode()).get("status") == "ok":
                            ready = True
                            break
                except Exception:
                    time.sleep(1.0)
            if not ready:
                raise SystemExit("llama-server did not become healthy; see logs")
            temperature = 0.0 if prompt_kind == "retrieval" else float(load_questions()["coherence"]["temperature"])
            top_p = 1.0 if prompt_kind == "retrieval" else float(load_questions()["coherence"]["top_p"])
            payload = {
                "prompt": prompt_text,
                "n_predict": N_PREDICT,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": 1 if temperature == 0.0 else 40,
                "seed": 42,
                "cache_prompt": False,
                "stream": False,
                "n_probs": 0,
            }
            print(f"[llama] request n_predict={N_PREDICT} temp={temperature}")
            t1 = time.time()
            resp = post_json(f"http://127.0.0.1:{port}/completion", payload, args.request_timeout)
            elapsed = time.time() - t1
            (run_dir / f"{prompt_id}.response.json").write_text(json.dumps(resp, indent=2) + "\n", encoding="utf-8")
            content = resp.get("content", "")
            (run_dir / f"{prompt_id}.txt").write_text(content, encoding="utf-8")
            timings = resp.get("timings", {})
            if prompt_kind == "retrieval":
                result = score_retrieval(content, load_questions())
                result["n_generated_tokens"] = len(resp.get("tokens_predicted", [])) if isinstance(resp.get("tokens_predicted"), list) else resp.get("tokens_predicted")
                result["timings"] = timings
                (run_dir / f"{prompt_id}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                (run_dir / "summary.md").write_text(retrieval_markdown(result, tag, meta), encoding="utf-8")
                print(f"[score] retrieval {result['passed']}/{result['total']}")
            else:
                cp = next(c for c in load_questions()["coherence"]["prompts"] if c["id"] == prompt_id)
                result = score_coherence(content, cp, load_questions()["coherence"]["thresholds"])
                result["timings"] = timings
                result["wall_seconds"] = elapsed
                (run_dir / f"{prompt_id}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                (run_dir / "summary.md").write_text(coherence_markdown(result, tag), encoding="utf-8")
                print(f"[score] coherence {result['verdict']}")
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=30)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    (run_dir / "run.json").write_text(json.dumps({
        "tag": tag, "context": ctx, "prompt": prompt_id, "server_cmd": server_cmd,
        "llama_ctx": nctx, "n_cpu_moe": ncmoe, "n_predict": N_PREDICT,
        "created_at": now_iso(),
    }, indent=2) + "\n", encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# score an already-landed continuation
# ---------------------------------------------------------------------------

def score_landed(args: argparse.Namespace) -> int:
    tag = args.tag or time.strftime("score-%Y%m%d-%H%M%S")
    run_dir = Path(args.out_dir) if args.out_dir else RESULTS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    model = Path(args.model)
    dt = Detokenizer(model)

    ids: list[int] = []
    text = ""
    if args.decode_ids:
        raw = Path(args.decode_ids).read_text(encoding="utf-8", errors="replace")
        ids = parse_ids_text(raw)
        text = dt.text(ids)
    elif args.engine_log:
        raw = Path(args.engine_log).read_text(encoding="utf-8", errors="replace")
        ids = parse_engine_decode_ids(raw)
        text = dt.text(ids)
    elif args.text:
        text = Path(args.text).read_text(encoding="utf-8", errors="replace")
    else:
        # Look in a run directory.
        candidates = [
            run_dir / f"{args.prompt}.ids.txt",
            run_dir / "retrieval.ids.txt",
            run_dir / "decode.ids.txt",
            run_dir / f"{args.prompt}.txt",
            run_dir / "retrieval.txt",
            run_dir / "decode.txt",
        ]
        for p in candidates:
            if p.exists():
                if p.suffix == ".txt" and p.name.endswith(".ids.txt"):
                    ids = parse_ids_text(p.read_text(encoding="utf-8", errors="replace"))
                    text = dt.text(ids)
                elif p.name.endswith(".ids.txt"):
                    ids = parse_ids_text(p.read_text(encoding="utf-8", errors="replace"))
                    text = dt.text(ids)
                else:
                    text = p.read_text(encoding="utf-8", errors="replace")
                break
        if not text:
            raise SystemExit(f"no continuation found under {run_dir}; pass --engine-log/--decode-ids/--text")

    if ids:
        (run_dir / f"{args.prompt}.ids.txt").write_text("\n".join(map(str, ids)) + "\n", encoding="utf-8")
    (run_dir / f"{args.prompt}.txt").write_text(text, encoding="utf-8")

    qdoc = load_questions()
    if args.prompt == "retrieval":
        result = score_retrieval(text, qdoc)
        result["n_generated_tokens"] = len(ids) or None
        result["source"] = args.engine_log or args.decode_ids or args.text or str(run_dir)
        (run_dir / "retrieval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (run_dir / "summary.md").write_text(retrieval_markdown(result, tag, None), encoding="utf-8")
        print(f"retrieval {result['passed']}/{result['total']} -> {run_dir/'summary.md'}")
    else:
        cp = next((c for c in qdoc["coherence"]["prompts"] if c["id"] == args.prompt), None)
        if cp is None:
            raise SystemExit(f"unknown prompt {args.prompt!r}; choose retrieval or one of "
                             f"{[c['id'] for c in qdoc['coherence']['prompts']]}")
        result = score_coherence(text, cp, qdoc["coherence"]["thresholds"])
        result["n_generated_tokens"] = len(ids) or None
        result["source"] = args.engine_log or args.decode_ids or args.text or str(run_dir)
        (run_dir / f"{args.prompt}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (run_dir / "summary.md").write_text(coherence_markdown(result, tag), encoding="utf-8")
        print(f"coherence {args.prompt}: {result['verdict']} -> {run_dir/'summary.md'}")
    return 0


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------

def self_test() -> int:
    qdoc = load_questions()
    n = len(qdoc["questions"])
    answers = [q["answer"] for q in qdoc["questions"]]

    numbered = "\n".join(f"{i}. {a}" for i, a in enumerate(answers, 1))
    r = score_retrieval(numbered, qdoc)
    ok = r["passed"] == n
    print(f"[self-test] numbered all-correct: {r['passed']}/{n} {'PASS' if ok else 'FAIL'}")
    failures = [x["id"] for x in r["items"] if not x["pass"]]
    if failures:
        print("  failed:", failures)

    # Wrong numbers and bare distractors must fail.
    bad = numbered.replace("2. 4172", "2. 4173")
    bad = bad.replace("8. 117", "8. 171")
    bad = bad.replace("15. 171", "15. 117")
    rb = score_retrieval(bad, qdoc)
    if rb["passed"] >= n:
        print("[self-test] wrong-number mutation unexpectedly passed")
        ok = False
    else:
        print(f"[self-test] wrong-number mutation: {rb['passed']}/{n} (expected < {n})")

    # Negated distractors must pass.
    neg = numbered.replace("13. Nikolai Bremen", "13. Nikolai Bremen, not Kestrel-8")
    neg = neg.replace("4. Kestrel-9", "4. Kestrel-9, not Kestrel-8")
    neg = neg.replace("11. Kestrel-9", "11. Kestrel-9, not Kestrel-8")
    neg = neg.replace("14. green", "14. green, not red")
    neg = neg.replace("8. 117", "8. 117 rather than 171")
    neg = neg.replace("15. 171", "15. 171 rather than 117")
    rn = score_retrieval(neg, qdoc)
    if rn["passed"] != n:
        print(f"[self-test] negation-aware items failed: {[x['id'] for x in rn['items'] if not x['pass']]}")
        ok = False
    else:
        print("[self-test] negation-aware distractors: PASS")

    # Prose fallback: all required terms in one block, no numbering.
    prose = " ".join(answers)
    rp = score_retrieval(prose, qdoc)
    print(f"[self-test] prose fallback: {rp['passed']}/{n} lenient, "
          f"{rp['passed_strict']}/{n} strict (screen, not a requirement)")
    if not rp["fallback_used"]:
        print("[self-test] fallback flag not set")
        ok = False

    # Number parsing.
    checks = [
        (numbers_in("thirty-eight"), 38),
        (numbers_in("thirty eight"), 38),
        (numbers_in("five"), 5),
        (numbers_in("4,167"), 4167),
    ]
    for got, want in checks:
        if want not in got:
            print(f"[self-test] number parser missing {want}: {got}")
            ok = False
    print("[self-test] number parser: PASS" if ok else "[self-test] number parser: FAIL")

    # Coherence screen.
    good = ("The novel follows Pierre Bezukhov, Natasha Rostova, and Andrew Bolkonsky through "
            "the Napoleonic wars. Its setting moves between Moscow, Petersburg, and the country "
            "estates, and its central events include the battle of Borodino and the French occupation. "
            "Tolstoy contrasts private family life with the public movement of armies and history.")
    cgood = score_coherence(good, qdoc["coherence"]["prompts"][0], qdoc["coherence"]["thresholds"])
    print(f"[self-test] coherence good sample: {cgood['verdict']} (expected PASS/WEAK)")
    if cgood["verdict"] == "FAIL":
        ok = False
    badc = "the " * 200
    cbad = score_coherence(badc, qdoc["coherence"]["prompts"][0], qdoc["coherence"]["thresholds"])
    print(f"[self-test] coherence degenerate sample: {cbad['verdict']} (expected FAIL)")
    if cbad["verdict"] != "FAIL":
        ok = False

    # Fixtures, if built.
    for ctx in CONTEXTS:
        probs = verify_context(ctx, Detokenizer(DEFAULT_MODEL))
        if probs:
            print(f"[self-test] fixture {ctx}: {len(probs)} problem(s)")
            for p in probs[:8]:
                print("  -", p)
            # Missing fixtures are not a self-test failure on a fresh tree;
            # a fixture that exists but fails verification is.
            if not all("missing" in p for p in probs):
                ok = False
        else:
            print(f"[self-test] fixture {ctx}: OK")

    print("[self-test] PASS" if ok else "[self-test] FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> int:
    qdoc = load_questions(Path(args.questions))
    tok = Tokenizer(Path(args.tokenizer) if args.tokenizer else None, Path(args.model))
    dt = Detokenizer(Path(args.model))
    contexts = [c.strip() for c in args.contexts.split(",") if c.strip()]
    for ctx in contexts:
        if ctx not in CONTEXTS:
            raise SystemExit(f"unknown context {ctx}")
        print(f"[build] {ctx} ...")
        r = build_context(ctx, qdoc, tok, dt, force=args.force)
        print(f"  source={r.source} base={r.base_prompt_tokens} doc={r.document_tokens} "
              f"suffix={r.suffix_tokens} probe={r.probe_tokens} max_keys={r.max_keys}")
        for f in r.facts:
            print(f"  {f.id} target={f.target_depth*100:5.1f}% token={f.target_token:6d} "
                  f"insert={f.insert_token:6d} measured={f.measured_depth*100:5.2f}% ({f.block_tokens} tok)")
    if args.coherence:
        coh = build_coherence_fixtures(qdoc, tok, dt, force=args.force)
        for c in coh:
            print(f"[coherence] {c['id']}: {c['tokens']} tokens -> {c['ids']}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    dt = Detokenizer(Path(args.model))
    any_bad = False
    for ctx in args.contexts.split(","):
        probs = verify_context(ctx.strip(), dt)
        if probs:
            any_bad = True
            print(f"{ctx}: {len(probs)} problem(s)")
            for p in probs:
                print("  -", p)
        else:
            meta = json.loads(Path(CONTEXTS[ctx.strip()]["meta"]).read_text(encoding="utf-8"))
            print(f"{ctx}: OK probe={meta['probe_tokens']} doc={meta['document_tokens']} "
                  f"max_keys={meta['max_keys']} depths="
                  + ",".join(f"{f['measured_depth']*100:.2f}%" for f in meta["facts"]))
    return 1 if any_bad else 0


def cmd_dry_run(args: argparse.Namespace) -> int:
    qdoc = load_questions()
    tok = Tokenizer(Path(args.tokenizer) if args.tokenizer else None, Path(args.model))
    dt = Detokenizer(Path(args.model))
    for ctx in ("500k", "128k", "32k"):
        if not Path(CONTEXTS[ctx]["meta"]).exists():
            build_context(ctx, qdoc, tok, dt)
        probs = verify_context(ctx, dt)
        if probs:
            print(f"{ctx}: fixture problems: {probs}")
            return 1
    m500 = json.loads(Path(CONTEXTS["500k"]["meta"]).read_text(encoding="utf-8"))
    m128 = json.loads(Path(CONTEXTS["128k"]["meta"]).read_text(encoding="utf-8"))
    m32 = json.loads(Path(CONTEXTS["32k"]["meta"]).read_text(encoding="utf-8"))
    print("== 500K Rust engine ==")
    print("  " + " ".join(command_for_context("500k", m500["probe_tokens"], m500["max_keys"],
                                                   Path(CONTEXTS["500k"]["out_ids"]), Path(args.engine),
                                                   Path(args.model), "prefill", 0.01, 1.0)))
    print("  " + " ".join(command_for_context("500k", m500["probe_tokens"], m500["max_keys"],
                                                   Path(CONTEXTS["500k"]["out_ids"]), Path(args.engine),
                                                   Path(args.model), "decode", 0.01, 1.0)))
    print(f"  probe={m500['probe_tokens']} + n_predict={N_PREDICT} = {m500['probe_tokens']+N_PREDICT}; max_keys={m500['max_keys']}")
    for cid in ("summary", "summary-facts", "continue-facts"):
        p = FIXTURES / f"coherence-500k-{cid}.ids"
        if p.exists():
            n = len(read_ids(p))
            mk = align_up(n + N_PREDICT + 64, 256)
            print(f"  coherence {cid}: " + " ".join(command_for_context("500k", n, mk, p, Path(args.engine),
                                                                       Path(args.model), "prefill", 1.0, 0.9)))
    print("\n== 128K llama.cpp baseline (same facts/questions) ==")
    print(f"  {args.llama_server} -m {args.model} -c {m128['llama_ctx']} -ngl 99 -fa on -ctk q4_0 -ctv q4_0 "
          f"-b 2048 -ub 256 --n-cpu-moe 6 -np 1 --no-context-shift --host 127.0.0.1 --port 8091")
    print(f"  probe={m128['probe_tokens']} + n_predict={N_PREDICT} = {m128['probe_tokens']+N_PREDICT}; ctx={m128['llama_ctx']}")
    print("\n== 32K llama.cpp baseline (same facts/questions) ==")
    print(f"  {args.llama_server} -m {args.model} -c {m32['llama_ctx']} -ngl 99 -fa on -ctk q4_0 -ctv q4_0 "
          f"-b 2048 -ub 256 --n-cpu-moe 0 -np 1 --no-context-shift --host 127.0.0.1 --port 8092")
    print(f"  probe={m32['probe_tokens']} + n_predict={N_PREDICT} = {m32['probe_tokens']+N_PREDICT}; ctx={m32['llama_ctx']}")
    markers, procs = gpu_busy()
    print(f"\nGPU owner markers: {markers or 'none'}; processes: {procs or 'none'}")
    print("Dry run only: no server, no engine, no typeperf was started.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--tokenizer", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build needle fixtures (CPU only)")
    b.add_argument("--contexts", default="500k,128k,32k")
    b.add_argument("--questions", default=str(QUESTIONS_PATH))
    b.add_argument("--force", action="store_true")
    b.add_argument("--coherence", action="store_true", help="also build the 500K coherence prompts")
    b.set_defaults(func=cmd_build)

    v = sub.add_parser("verify", help="verify fixture depths and token budgets (CPU only)")
    v.add_argument("--contexts", default="500k,128k,32k")
    v.set_defaults(func=cmd_verify)

    s = sub.add_parser("self-test", help="score synthetic answers and verify fixtures (CPU only)")
    s.set_defaults(func=lambda a: self_test())

    d = sub.add_parser("dry-run", help="build/verify and print commands; launch nothing")
    d.add_argument("--engine", default=str(DEFAULT_ENGINE))
    d.add_argument("--llama-server", default=str(DEFAULT_LLAMA_SERVER))
    d.set_defaults(func=cmd_dry_run)

    r = sub.add_parser("run", help="run the 500K Rust engine (GPU guarded)")
    r.add_argument("--context", default="500k", choices=["500k"])
    r.add_argument("--prompt", default="retrieval",
                   choices=["retrieval", "summary", "summary-facts", "continue-facts"])
    r.add_argument("--stage", default="all", choices=["all", "prefill", "decode"])
    r.add_argument("--tag", default=None)
    r.add_argument("--engine", default=str(DEFAULT_ENGINE))
    r.add_argument("--prefill-timeout", type=float, default=6 * 3600)
    r.add_argument("--decode-timeout", type=float, default=2 * 3600)
    r.add_argument("--i-own-the-gpu", action="store_true")
    r.add_argument("--force", action="store_true")
    r.set_defaults(func=run_engine)

    l = sub.add_parser("llama", help="run a 32K/128K llama.cpp baseline (GPU guarded)")
    l.add_argument("--context", required=True, choices=["128k", "32k"])
    l.add_argument("--prompt", default="retrieval")
    l.add_argument("--tag", default=None)
    l.add_argument("--llama-server", default=str(DEFAULT_LLAMA_SERVER))
    l.add_argument("--port", type=int, default=8091)
    l.add_argument("--n-cpu-moe", type=int, default=None)
    l.add_argument("--startup-timeout", type=float, default=900)
    l.add_argument("--request-timeout", type=float, default=4 * 3600)
    l.add_argument("--i-own-the-gpu", action="store_true")
    l.add_argument("--force", action="store_true")
    l.set_defaults(func=run_llama)

    sc = sub.add_parser("score", help="score an already-landed continuation (CPU only)")
    sc.add_argument("--prompt", default="retrieval")
    sc.add_argument("--tag", default=None)
    sc.add_argument("--out-dir", default=None)
    sc.add_argument("--engine-log", default=None)
    sc.add_argument("--decode-ids", default=None)
    sc.add_argument("--text", default=None)
    sc.set_defaults(func=score_landed)
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
