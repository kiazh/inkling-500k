"""Build the 16K sibling fixture: fixtures/qa-gt16k.json + .tsv.

`unb16` sees only the first 16,384 tokens of fixtures/prompt-500k.txt.
This builder refuses any passage that ends after that boundary.

Usage:
    python scripts/build-qa-gt16k.py
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "fixtures" / "prompt-500k.txt"
IDS = ROOT / "fixtures" / "prompt-500k.ids"
DETOK = ROOT / "scripts" / "detok_inkling.py"
OUT_JSON = ROOT / "fixtures" / "qa-gt16k.json"
OUT_TSV = ROOT / "fixtures" / "qa-gt16k.tsv"
TOKENIZER = ROOT / "build" / "llama-b12810-xkv" / "build-vulkan" / "bin" / "llama-tokenize.exe"
MODEL = ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"

PREFIX_TOKENS = 16384
PREFIX_CHARS = 62248  # verified below against the first 16,384 token ids

# id, category, question, answer, rule, match, passage markers
QUESTIONS = [
    (
        "k01", "named-action",
        ("Who suggested to Prince Vasili that Anatole should marry Princess "
        "Mary Bolkonskaya?"),
        "Anna Pavlovna Scherer",
        ("The passage names Anna Pavlovna as the speaker who proposes the "
        "match and names Princess Mary Bolkonskaya."),
        {"kind": "text",
         "all_of": [["anna pavlovna", "annette", "scherer"]],
         "none_of": []},
        [("Anna Pavlovna meditated.",
          'She is a relation of yours, Princess Mary\nBolkonskaya."')],
    ),
    (
        "k02", "named-action",
        ("Who fetched the little princess's workbag at Anna Pavlovna's "
        "soiree?"),
        "Prince Hippolyte",
        ("The passage has the little princess say 'Fetch me my workbag', "
        "then says 'Prince Hippolyte, having brought the workbag...'."),
        {"kind": "text", "all_of": [["hippolyte"]], "none_of": []},
        [('"Wait a moment, I\'ll get my work', "seated himself beside her.")],
    ),
    (
        "k03", "place",
        "In which city was Count Bezukhov lying dying?",
        "Moscow",
        ("The passage says Count Bezukhov, the grandee of Catherine's time, "
        "'now lay dying in Moscow'."),
        {"kind": "text", "all_of": [["moscow"]], "none_of": []},
        [("young man was an illegitimate son of Count Bezukhov",
          "who now lay dying in Moscow.")],
    ),
    (
        "k04", "place",
        ("In which city was Anna Pavlovna's drawing room, where the opening "
        "soiree takes place?"),
        "Petersburg",
        ("The passage says 'The highest Petersburg society was assembled "
        "there' in Anna Pavlovna's drawing room."),
        {"kind": "text", "all_of": [["petersburg"]], "none_of": []},
        [("Anna Pavlovna's drawing room was gradually filling.",
          "alike in the social circle to which they belonged.")],
    ),
    (
        "k05", "numeric",
        "How much did Anatole cost Prince Vasili each year?",
        "40,000 rubles",
        ("Prince Vasili says 'Anatole is costing me forty thousand rubles a "
        "year'."),
        {"kind": "numeric", "numeric": 40000, "unit": "rubles"},
        [('"Do you know," he said at last', "if he goes on like this?\"")],
    ),
    (
        "k06", "numeric",
        "How old was Pierre when he returned to Moscow from abroad?",
        "twenty",
        ("The passage says Pierre was sent abroad at ten and 'had remained "
        "away till he was twenty. When he returned to Moscow...'."),
        {"kind": "numeric", "numeric": 20, "unit": "years"},
        [("Pierre at the age of ten had been sent abroad",
          "father dismissed the abbe")],
    ),
    (
        "k07", "relationship",
        "Who was the illegitimate son of Count Bezukhov?",
        "Pierre Bezukhov",
        ("The passage describes the stout young man as 'an illegitimate son "
        "of Count Bezukhov' and then names him: 'when she saw Pierre enter'."),
        {"kind": "text", "all_of": [["pierre"]], "none_of": []},
        [("One of the next arrivals was a stout, heavily built young man",
          "when she saw Pierre enter.")],
    ),
    (
        "k08", "relationship",
        "Who was Prince Andrew Bolkonski's wife?",
        "Lise (the little princess)",
        ("The passage has Anna Pavlovna ask Bolkonski 'And Lise, your wife?' "
        "and he answers 'She will go to the country.'"),
        {"kind": "text", "all_of": [["lise", "liza"]], "none_of": []},
        [('"General Kutuzov," said Bolkonski', "She will go to the country.")],
    ),
    (
        "k09", "named-action",
        "Who told the story of the Duc d'Enghien at Anna Pavlovna's soiree?",
        "the Vicomte de Mortemart",
        ("The first passage names 'le Vicomte de Mortemart' among the "
        "expected guests; the second says 'The vicomte told his tale very "
        "neatly' and summarizes the Duc d'Enghien anecdote."),
        {"kind": "text", "all_of": [["vicomte", "mortemart"]], "none_of": []},
        [("I am expecting\ntwo very interesting men tonight",
          "one of the genuine emigres, the good ones."),
         ("The vicomte told his tale very neatly.",
          "Bonaparte subsequently repaid by death.")],
    ),
    (
        "k10", "summary",
        ("Summarize the conversation between Prince Andrew and Pierre in "
        "Andrew's study."),
        ("Andrew asks Pierre about his career choice; Pierre has not decided. "
        "Pierre criticizes the war against Napoleon, and Andrew says he is "
        "going because the life he is leading here does not suit him."),
        ("Rubric: Andrew, Pierre, war, career/profession/guardsman/"
        "diplomatist, and Andrew's dissatisfaction ('does not suit me'). "
        "All five must appear."),
        {"kind": "rubric",
         "all_of": [["andrew"], ["pierre"], ["war"],
                    ["career", "profession", "guardsman", "diplomatist"],
                    ["does not suit me", "does not suit him", "does not suit",
                     "dissatisfied", "unhappy", "restless"]],
         "none_of": []},
        [("Pierre reaching the house first went into Prince Andrew's study",
          "I am going because the life I am leading here does not suit me!")],
    ),
]


RISK = {
    # id: (level, note).  Marked, not dropped: the fact is in the prefix, but a
    # model that knows the novel could answer without reading it.
    "k01": ("medium", "Anna Pavlovna's matchmaking is a well-known opening beat."),
    "k02": ("low", "The workbag is a low-salience stage detail."),
    "k03": ("medium", "Count Bezukhov's death is a central plot fact."),
    "k04": ("medium", "Petersburg as the opening setting is widely known."),
    "k05": ("low", "The 40,000-rouble annual cost is a specific number."),
    "k06": ("low", "Pierre's return at twenty is a specific age."),
    "k07": ("high", "Pierre's illegitimacy is a central family fact."),
    "k08": ("high", "Lise as Andrew's wife is a central family fact."),
    "k09": ("low", "The Vicomte de Mortemart is a low-salience guest."),
    "k10": ("medium", "The opening conversation is famous, but the rubric "
                      "requires specific details."),
}


def token_count(text: str) -> int:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".txt", delete=False, newline=""
    ) as handle:
        handle.write(text)
        path = Path(handle.name)
    try:
        proc = subprocess.run(
            [str(TOKENIZER), "-m", str(MODEL), "-f", str(path), "--show-count"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.stderr[-2000:])
        match = re.search(r"Total number of tokens:\s*(\d+)", proc.stdout)
        if not match:
            raise SystemExit("cannot parse token count:\n" + proc.stdout[-2000:])
        return int(match.group(1))
    finally:
        path.unlink(missing_ok=True)


def extract(prompt: str, qid: str, markers: list[tuple[str, str]]) -> list[dict]:
    passages = []
    for start, end in markers:
        count = prompt.count(start)
        if count != 1:
            raise SystemExit(
                f"{qid}: start marker occurs {count} times, need exactly 1: "
                f"{start!r}"
            )
        offset = prompt.find(start)
        stop = prompt.find(end, offset)
        if stop < 0:
            raise SystemExit(f"{qid}: end marker not found after start: {end!r}")
        stop += len(end)
        if stop > PREFIX_CHARS:
            raise SystemExit(
                f"{qid}: passage ends at char {stop}, past the 16K prefix "
                f"({PREFIX_CHARS})"
            )
        passages.append({"offset": offset, "text": prompt[offset:stop]})
    return passages


def detok_prefix(tokens: int) -> str:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".txt", delete=False, newline=""
    ) as handle:
        path = Path(handle.name)
    path.unlink(missing_ok=True)
    try:
        proc = subprocess.run(
            [sys.executable, str(DETOK), "--ids", str(IDS), "--n", str(tokens),
             "--out", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.stderr[-2000:])
        return path.read_text(encoding="utf-8")
    finally:
        path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    prompt = PROMPT.read_text(encoding="utf-8")
    if len(prompt) != 1907817:
        raise SystemExit(f"unexpected prompt length {len(prompt)}")
    prefix = detok_prefix(PREFIX_TOKENS)
    if len(prefix) != PREFIX_CHARS or prompt[:PREFIX_CHARS] != prefix:
        raise SystemExit(
            f"first {PREFIX_TOKENS} token ids do not match prompt[:{PREFIX_CHARS}] "
            f"(detok chars={len(prefix)})"
        )
    if token_count(prompt[:PREFIX_CHARS]) != PREFIX_TOKENS:
        raise SystemExit(f"prompt[:{PREFIX_CHARS}] is not {PREFIX_TOKENS} tokens")

    questions = []
    for qid, category, question, answer, rule, match, markers in QUESTIONS:
        passages = extract(prompt, qid, markers)
        for passage in passages:
            start = passage["offset"]
            end = start + len(passage["text"])
            passage["token_pos"] = token_count(prompt[:start])
            passage["token_end"] = token_count(prompt[:end])
            if passage["token_pos"] >= PREFIX_TOKENS:
                raise SystemExit(f"{qid}: start token {passage['token_pos']} >= 16,384")
            if passage["token_end"] > PREFIX_TOKENS:
                raise SystemExit(f"{qid}: end token {passage['token_end']} > 16,384")
        primary = passages[0]
        depth = primary["offset"] / len(prompt)
        questions.append({
            "id": qid,
            "category": category,
            "question": question,
            "answer": answer,
            "answer_rule": rule,
            "match": match,
            "passages": passages,
            "token_position": primary["token_pos"],
            "token_pos": primary["token_pos"],
            "depth": depth,
            "prefix_fraction": primary["offset"] / PREFIX_CHARS,
            "memorisation_risk": RISK[qid][0],
            "memorisation_note": RISK[qid][1],
        })
        print(
            f"{qid:4} {category:14} offset={primary['offset']:>6,} "
            f"depth={depth:6.2%} tokens={primary['token_pos']:>5,}-"
            f"{primary['token_end']:>5,} passages={len(passages)}"
        )

    fixture = {
        "schema": "inkling-qa-groundtruth-v1",
        "name": "war-and-peace-16k",
        "created": "2026-11-29",
        "prompt": "fixtures/prompt-500k.txt",
        "prompt_chars": len(prompt),
        "prompt_tokens": 499995,
        "token_bound": PREFIX_TOKENS,
        "prefix_chars": PREFIX_CHARS,
        "prefix_tokens": PREFIX_TOKENS,
        "scope": "First 16,384 tokens of fixtures/prompt-500k.txt "
                 "(62,248 chars), the prefix used by unb16.",
        "selection": {
            "categories": {
                "named-action": 3,
                "place": 2,
                "numeric": 2,
                "relationship": 2,
                "summary": 1,
            },
            "method": "Every passage and every token position is inside the "
                      "first 16,384 tokens.  Passages are located by unique "
                      "start/end markers and copied verbatim.  Answers are "
                      "stated outright in the prefix; no later-book facts.",
            "why_10": "The first 16K covers Book One chapters I-VI and the "
                      "start of VII.  It contains enough explicit places, "
                      "numbers and relationships for 10 questions; later "
                      "characters and events (Natasha, Bald Hills, the Rostov "
                      "name day, Austerlitz) are outside the prefix and are "
                      "not used.",
            "anti_memorisation": "Favours low-salience prefix details (the "
                                 "workbag, Anatole's 40,000-ruble cost, "
                                 "Pierre's return at twenty, the Vicomte de "
                                 "Mortemart) over title-level facts.  The "
                                 "summary rubric is the weakest against a "
                                 "pretrained model.",
        },
        "questions": questions,
    }
    OUT_JSON.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8", newline="\n")

    lines = ["# id\tcategory\tquestion\tanswer\ttoken_pos\tdepth"]
    for q in questions:
        lines.append(
            f"{q['id']}\t{q['category']}\t{q['question']}\t{q['answer']}\t"
            f"{q['token_position']}\t{q['depth']:.6f}"
        )
    OUT_TSV.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")
    print(f"wrote {OUT_TSV} ({OUT_TSV.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
