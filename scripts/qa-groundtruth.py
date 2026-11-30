"""Score answers against the War and Peace 500K ground-truth Q&A set.

The set lives in ``fixtures/qa-groundtruth-500k.json``.  A 10-question
sibling for the first 16,384-token prefix (``unb16``) lives in
``fixtures/qa-gt16k.json``; select it with ``--fixture``.  Every question has
one or more verbatim passages copied from ``fixtures/prompt-500k.txt`` and a
match rule:

* ``text``    -- one or more conjunctive keyword groups (all must match)
* ``numeric`` -- an exact number, accepting digits or English number words
* ``rubric``  -- conjunctive keyword groups for a summary answer

``none_of`` terms are distractors: they fail an answer unless the mention is
negated ("not Nesvitski, but Rostov").  Negation is handled heuristically;
see ``docs/qa-groundtruth.md`` for what the gate can and cannot catch.

Usage:
    python scripts/qa-groundtruth.py --self-test
    python scripts/qa-groundtruth.py --verify
    python scripts/qa-groundtruth.py --fixture fixtures/qa-gt16k.json --verify
    python scripts/qa-groundtruth.py --verify --tokenizer <path-to-llama-tokenize>
    python scripts/qa-groundtruth.py --answers results/qa.tsv --gate 18
    python scripts/qa-groundtruth.py --id n01 --answer "Nikolai Rostov"

Answers file formats (auto-detected):
    JSONL: {"id": "n01", "answer": "..."}
    TSV:   n01<TAB>answer          (a 3-column id/question/answer file also works)
    Markdown: ## n01 - question ... a fenced answer block (serve-500k style)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures" / "qa-groundtruth-500k.json"
FIXTURE16K = ROOT / "fixtures" / "qa-gt16k.json"
PROMPT = ROOT / "fixtures" / "prompt-500k.txt"

# Russian / French / English forms that appear in the Maude translation or in
# model answers.  Applied on word boundaries, longest key first.
ALIASES = {
    "andre": "andrew",
    "andrei": "andrew",
    "andrey": "andrew",
    "andrushka": "andrew",
    "nikolai": "nicholas",
    "nikolay": "nicholas",
    "kolya": "nicholas",
    "pyotr": "pierre",
    "peter": "pierre",
    "helena": "helene",
    "elena": "helene",
    "ellen": "helene",
    "liza": "lise",
    "elizabeth": "lise",
    "sofia": "sonya",
    "sofya": "sonya",
    "vasily": "vasili",
    "vassily": "vasili",
    "anatol": "anatole",
    "anatoly": "anatole",
    "hippolyt": "hippolyte",
    "danilo": "daniel",
    "natalya": "natasha",
    "natalie": "natasha",
    "dolokhoff": "dolokhov",
    "kutuzoff": "kutuzov",
    "bezukov": "bezukhov",
    "bolkonsky": "bolkonski",
    "annette": "anna pavlovna",
    "maria": "mary",
}

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
MULTIPLIERS = {"hundred": 100, "thousand": 1000, "million": 1000000}

NEGATION_RE = re.compile(
    r"\b(not|never|no|none|neither|nor|without|cannot|can't|won't|"
    r"isn't|wasn't|weren't|didn't|doesn't|don't|hadn't|hasn't|haven't|ain't)\b"
)
AFTER_NEGATION_RE = re.compile(
    r"^\s*(?:was|is|were|are|did|does|do|had|has|have|would|will|can|could|"
    r"shall|should|may|might)?\s*(?:not|never)\b"
)
BENIGN_NOT = {"long", "just", "merely", "simply", "only", "all", "every",
              "many", "much", "soon", "far"}


def fold(text: str) -> str:
    """Lowercase, strip accents, and normalise typographic punctuation."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2013", "-").replace("\u2014", "-"))
    return text.lower()


def normalize(text: str) -> str:
    """Fold, collapse whitespace, and canonicalise known name variants."""
    text = re.sub(r"\s+", " ", fold(text)).strip()
    for src, dst in sorted(ALIASES.items(), key=lambda item: -len(item[0])):
        text = re.sub(
            r"(?<![a-z0-9])" + re.escape(src) + r"(?![a-z0-9])", dst, text
        )
    return text


def phrase_regex(phrase: str) -> re.Pattern[str]:
    phrase = normalize(phrase)
    body = re.escape(phrase).replace(r"\ ", r"\s+")
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])")


def negated(text: str, start: int, end: int) -> bool:
    """Return True when the span at [start, end) is negated.

    Looks at the last five words of the current clause and at an auxiliary
    "was not / did not" immediately after the span.  This catches the forms
    used by the self-test and by ordinary answers; it is deliberately
    conservative rather than a parser.
    """
    clause_start = max(text.rfind(ch, 0, start) for ch in ".!?;") + 1
    before = text[clause_start:start]
    window = " ".join(before.split()[-5:])
    window = window.replace("not only", " ").replace("no doubt", " ")
    # "not X, but Y": Y is the positive alternative, not a negated mention.
    window = re.split(r"\bbut\b", window)[-1]
    if re.search(r"\b(rather than|instead of|as opposed to|unlike)\s*$", window):
        return True
    matches = list(NEGATION_RE.finditer(window))
    if matches:
        tail = window[matches[-1].end():].strip()
        first = tail.split()[0] if tail.split() else ""
        if first not in BENIGN_NOT:
            return True
    return bool(AFTER_NEGATION_RE.match(text[end:end + 35]))


def live_occurrences(text: str, phrase: str) -> list[tuple[int, int]]:
    """Occurrences of ``phrase`` that are not negated."""
    return [
        (match.start(), match.end())
        for match in phrase_regex(phrase).finditer(text)
        if not negated(text, match.start(), match.end())
    ]


def group_match(text: str, alternatives: list[str]) -> tuple[bool, str | None]:
    for alternative in alternatives:
        if live_occurrences(text, alternative):
            return True, alternative
    return False, None


def contains_group(text: str, alternatives: list[str]) -> tuple[bool, str | None]:
    """Source-passage check: negated mentions still count as textual support.

    A novel passage can contain phrases like 'take no part' or 'I don't speak
    of Anatole'; those are not model answers and must not be run through the
    answer-side negation filter.
    """
    for alternative in alternatives:
        if phrase_regex(alternative).search(text):
            return True, alternative
    return False, None


def forbidden_hits(text: str, alternatives: list[str]) -> list[str]:
    hits = []
    for alternative in alternatives:
        if live_occurrences(text, alternative):
            hits.append(alternative)
    return hits


def parse_numbers(text: str) -> list[tuple[float, int, int]]:
    """Extract numbers written as digits or English words.

    Handles ``43,000`` and ``forty-three thousand``.  Ordinals such as
    ``second`` are deliberately not parsed: "Dolokhov's second" is a person.
    """
    text = text.replace("-", " ")
    tokens = [
        (match.group(0), match.start(), match.end())
        for match in re.finditer(r"[a-z]+|\d+(?:[.,]\d+)?", text)
    ]
    out: list[tuple[float, int, int]] = []
    index = 0
    while index < len(tokens):
        word, start, end = tokens[index]
        if re.fullmatch(r"\d+(?:[.,]\d+)?", word):
            out.append((float(word.replace(",", "")), start, end))
            index += 1
            continue
        if word not in NUMBER_WORDS and word not in MULTIPLIERS:
            index += 1
            continue

        # "one" is usually a pronoun.  Skip the obvious non-numeric uses.
        if word == "one":
            previous = tokens[index - 1][0] if index else ""
            following = tokens[index + 1][0] if index + 1 < len(tokens) else ""
            if previous in {"no", "any", "some", "every", "each"}:
                index += 1
                continue
            if following in {"of", "another", "day", "thing", "side"}:
                index += 1
                continue

        total = 0
        current = 0
        seen = False
        last_end = end
        cursor = index
        while cursor < len(tokens):
            word, _, end = tokens[cursor]
            if word == "and" and seen:
                cursor += 1
                continue
            if word in NUMBER_WORDS:
                current += NUMBER_WORDS[word]
                seen = True
                last_end = end
                cursor += 1
                continue
            if word in MULTIPLIERS:
                multiplier = MULTIPLIERS[word]
                if multiplier == 100:
                    current = max(1, current) * 100
                else:
                    total += max(1, current) * multiplier
                    current = 0
                seen = True
                last_end = end
                cursor += 1
                continue
            break
        if seen:
            out.append((float(total + current), start, last_end))
        index = max(cursor, index + 1)
    return out


def score_answer(question: dict, answer: str) -> dict:
    """Score one answer.  Returns a JSON-serialisable result dict."""
    text = normalize(answer)
    match = question["match"]
    result = {
        "id": question["id"],
        "category": question["category"],
        "passed": False,
        "missing": [],
        "matched": [],
        "forbidden": [],
        "numbers": [],
        "answer": (answer or "").strip(),
    }
    if not text:
        result["missing"] = ["<empty answer>"]
        return result

    if match.get("kind") == "numeric":
        target = float(match["numeric"])
        tolerance = float(match.get("tolerance", 0))
        found = parse_numbers(text)
        result["numbers"] = [value for value, _, _ in found]
        live = [
            value for value, start, end in found
            if abs(value - target) <= tolerance and not negated(text, start, end)
        ]
        if live:
            result["matched"].append(str(match["numeric"]))
            result["passed"] = True
        else:
            result["missing"].append(str(match["numeric"]))
        return result

    for group in match.get("all_of", []):
        ok, alternative = group_match(text, group)
        if ok:
            result["matched"].append(alternative)
        else:
            result["missing"].append("|".join(group))
    result["forbidden"] = forbidden_hits(text, match.get("none_of", []))
    result["passed"] = not result["missing"] and not result["forbidden"]
    return result


def load_fixture(path: Path = FIXTURE) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def read_answers(path: Path) -> dict[str, str]:
    """Read id -> answer from JSONL, TSV, or a serve-500k style transcript."""
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl" or raw.lstrip().startswith("{"):
        answers = {}
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = row.get("id") or row.get("question_id") or row.get("qid")
            if qid:
                answers[str(qid)] = str(row.get("answer", row.get("response", "")))
        return answers

    if re.search(r"(?m)^##\s+\S+\s+[-\u2014]\s+", raw):
        answers = {}
        current = None
        buffer: list[str] = []
        in_fence = False

        def flush() -> None:
            if current is not None:
                answers[current] = "\n".join(buffer).strip()

        for line in raw.splitlines():
            heading = re.match(r"^##\s+(\S+)\s+[-\u2014]\s+", line)
            if heading:
                flush()
                current = heading.group(1)
                buffer = []
                in_fence = False
                continue
            if current is None:
                continue
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if not in_fence and stripped.startswith("- "):
                continue
            buffer.append(line)
        flush()
        return answers

    answers = {}
    for line in raw.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 2:
            continue
        if fields[0].strip().lower() == "id":
            continue
        answers[fields[0].strip()] = fields[-1].strip()
    return answers


def score_transcript(fixture: dict, answers: dict[str, str]) -> dict:
    rows = []
    for question in fixture["questions"]:
        qid = question["id"]
        rows.append(score_answer(question, answers.get(qid, "")))
    passed = sum(1 for row in rows if row["passed"])
    return {"total": len(rows), "passed": passed, "rows": rows,
            "missing_ids": [question["id"] for question in fixture["questions"]
                            if question["id"] not in answers]}


def token_count(prefix: str, tokenizer: Path, model: Path) -> int:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".txt", delete=False, newline=""
    ) as handle:
        handle.write(prefix)
        path = Path(handle.name)
    try:
        proc = subprocess.run(
            [str(tokenizer), "-m", str(model), "-f", str(path), "--show-count"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.stderr[-2000:])
        match = re.search(r"Total number of tokens:\s*(\d+)", proc.stdout)
        if not match:
            raise SystemExit("could not parse token count from:\n" + proc.stdout[-2000:])
        return int(match.group(1))
    finally:
        path.unlink(missing_ok=True)


def verify(fixture: dict, prompt_path: Path, tokenizer: Path | None,
           model: Path | None) -> bool:
    prompt = prompt_path.read_text(encoding="utf-8")
    problems: list[str] = []
    seen_ids: set[str] = set()

    print(f"prompt: {prompt_path} ({len(prompt):,} chars)")
    print(f"fixture: {len(fixture['questions'])} questions")
    if fixture.get("token_bound") is not None:
        print(f"token bound: start < {fixture['token_bound']:,}; "
              f"passage end <= {fixture['token_bound']:,}")
    if len(prompt) != fixture.get("prompt_chars"):
        problems.append(
            f"prompt length {len(prompt)} != fixture prompt_chars "
            f"{fixture.get('prompt_chars')}"
        )

    for question in fixture["questions"]:
        qid = question["id"]
        if qid in seen_ids:
            problems.append(f"{qid}: duplicate id")
        seen_ids.add(qid)
        if not question.get("question") or not question.get("answer"):
            problems.append(f"{qid}: missing question or answer")
        if not question.get("answer_rule"):
            problems.append(f"{qid}: missing answer_rule")
        passages = question.get("passages", [])
        if not passages:
            problems.append(f"{qid}: no passages")
            continue

        bound = fixture.get("token_bound")
        prefix_chars = fixture.get("prefix_chars")
        if bound is not None and prefix_chars is None:
            problems.append(f"{qid}: token_bound set but prefix_chars missing")

        passage_ok = True
        token_ok = True
        token_text = "n/a"
        expected_primary = int(question.get("token_position", -1))
        if expected_primary < 0:
            token_ok = False
            problems.append(f"{qid}: token_position missing")
        elif bound is not None and expected_primary >= bound:
            token_ok = False
            problems.append(
                f"{qid}: token_position {expected_primary} >= bound {bound}"
            )
        elif bound is None and expected_primary > fixture.get("prompt_tokens", 0):
            token_ok = False
            problems.append(
                f"{qid}: token_position {expected_primary} out of range"
            )
        if question.get("token_pos") is not None:
            if int(question["token_pos"]) != expected_primary:
                token_ok = False
                problems.append(
                    f"{qid}: token_pos {question['token_pos']} != "
                    f"token_position {expected_primary}"
                )

        for index, passage in enumerate(passages):
            offset = passage["offset"]
            text = passage["text"]
            end = offset + len(text)
            if prompt[offset:end] != text:
                passage_ok = False
                actual = prompt.find(text)
                problems.append(
                    f"{qid}: passage not verbatim at offset {offset} "
                    f"(find -> {actual})"
                )
            if not text.strip():
                problems.append(f"{qid}: empty passage")
            if prefix_chars is not None and end > prefix_chars:
                passage_ok = False
                problems.append(
                    f"{qid}: passage ends at char {end}, past prefix_chars "
                    f"{prefix_chars}"
                )

            stored_start = passage.get("token_pos")
            stored_end = passage.get("token_end")
            if bound is not None:
                if stored_start is None or stored_end is None:
                    token_ok = False
                    problems.append(
                        f"{qid}: passage at {offset} lacks token_pos/token_end"
                    )
                else:
                    if not 0 <= int(stored_start) < bound:
                        token_ok = False
                        problems.append(
                            f"{qid}: passage start token {stored_start} outside "
                            f"[0, {bound})"
                        )
                    if not 0 <= int(stored_end) <= bound:
                        token_ok = False
                        problems.append(
                            f"{qid}: passage end token {stored_end} outside "
                            f"[0, {bound}]"
                        )

            if tokenizer and model:
                actual_start = token_count(prompt[:offset], tokenizer, model)
                actual_end = token_count(prompt[:end], tokenizer, model)
                if index == 0:
                    token_text = (
                        f"{actual_start}-{actual_end}"
                        if bound is not None else f"{actual_start}"
                    )
                    if actual_start != expected_primary:
                        token_ok = False
                        problems.append(
                            f"{qid}: token_position {expected_primary} != "
                            f"prefix count {actual_start}"
                        )
                if stored_start is not None and actual_start != int(stored_start):
                    token_ok = False
                    problems.append(
                        f"{qid}: passage start token {stored_start} != "
                        f"prefix count {actual_start}"
                    )
                if stored_end is not None and actual_end != int(stored_end):
                    token_ok = False
                    problems.append(
                        f"{qid}: passage end token {stored_end} != "
                        f"prefix count {actual_end}"
                    )
                if bound is not None:
                    if actual_start >= bound:
                        token_ok = False
                        problems.append(
                            f"{qid}: actual start token {actual_start} >= {bound}"
                        )
                    if actual_end > bound:
                        token_ok = False
                        problems.append(
                            f"{qid}: actual end token {actual_end} > {bound}"
                        )
            elif index == 0:
                if stored_start is not None:
                    token_text = (
                        f"{stored_start}-{stored_end}"
                        if stored_end is not None else str(stored_start)
                    )
                else:
                    token_text = str(expected_primary)

        blob = normalize(" ".join(passage["text"] for passage in passages))
        match = question["match"]
        answer_ok = True
        if match.get("kind") == "numeric":
            target = float(match["numeric"])
            tolerance = float(match.get("tolerance", 0))
            if not any(abs(value - target) <= tolerance
                       for value, _, _ in parse_numbers(blob)):
                answer_ok = False
                problems.append(
                    f"{qid}: numeric answer {match['numeric']} not in passages"
                )
        else:
            for group in match.get("all_of", []):
                ok, _ = contains_group(blob, group)
                if not ok:
                    answer_ok = False
                    problems.append(
                        f"{qid}: keyword group {'|'.join(group)} not in passages"
                    )

        offset = passages[0]["offset"]
        depth = offset / len(prompt)
        expected_depth = question.get("depth")
        depth_ok = expected_depth is None or abs(depth - expected_depth) < 1e-9
        if not depth_ok:
            problems.append(f"{qid}: depth {depth:.6f} != {expected_depth:.6f}")

        print(
            f"{qid:5} {question['category']:14} offset={offset:>8,} "
            f"depth={depth:6.2%} tok={token_text:>18} "
            f"passage={'ok' if passage_ok else 'FAIL'} "
            f"answer={'ok' if answer_ok else 'FAIL'} "
            f"token={'ok' if token_ok else 'FAIL'}"
        )

    if problems:
        print("\nVERIFY FAIL")
        for problem in problems:
            print("  -", problem)
        return False
    print("\nVERIFY OK: every passage is verbatim; every answer is supported; "
          "positions and depths are consistent.")
    if fixture.get("token_bound") is not None:
        print(f"token bound: every passage starts before {fixture['token_bound']:,} "
              f"and ends at or before {fixture['token_bound']:,}.")
    return True


SELF_TEST_CASES = [
    # id, answer, expected pass
    ("n01", "Nikolai Rostov agreed to be Dolokhov's second.", True),
    ("n01", "Nicholas Rostov", True),
    ("n01", "Rostov", True),
    ("n01", "Nesvitski was Dolokhov's second.", False),
    ("n01", "Nikolai Ros", False),
    ("n01", "It was not Nesvitski; it was Rostov.", True),
    ("n01", "It was not Nesvitski, but Rostov.", True),
    ("n01", "Rostov, rather than Nesvitski, was Dolokhov's second.", True),
    ("n01", "Nesvitski was Dolokhov's second, not Rostov.", False),
    ("n01", "", False),
    ("n02", "Mademoiselle Bourienne", True),
    ("n02", "Bourienne came in and kissed her.", True),
    ("n02", "Lise", False),
    ("n02", "Mademoiselle Bour", False),
    ("n03", "Princess Mary had hung the icon round his neck.", True),
    ("n03", "Maria Bolkonskaya", True),
    ("n03", "Princess Mar", False),
    ("n04", "Daniel caught the wolf.", True),
    ("n04", "Danilo seized the wolf by the ears.", True),
    ("n04", "Nicholas caught the wolf.", False),
    ("n05", "Marya Dmitrievna intercepted the note and locked her in.", True),
    ("n05", "Maria Dmitrievna intercepted the note.", True),
    ("n05", "Sonya intercepted the note.", False),
    ("p01", "Sokolniki", True),
    ("p01", "Otradnoe", False),
    ("p02", "Povarskaya Street", True),
    ("p02", "Bald Hills", False),
    ("p03", "Otradnoe", True),
    ("p03", "Bald Hills", False),
    ("p04", "Bald Hills", True),
    ("p04", "Otradnoe", False),
    ("p05", "Torzhok", True),
    ("p05", "Moscow", False),
    ("num01", "twelve", True),
    ("num01", "12 children", True),
    ("num01", "ten", False),
    ("num02", "16", True),
    ("num02", "sixteen years old", True),
    ("num02", "thirteen", False),
    ("num03", "three days", True),
    ("num03", "two days", False),
    ("num04", "43,000 rubles", True),
    ("num04", "forty-three thousand rubles", True),
    ("num04", "34,000 rubles", False),
    ("num04", "forty-three", False),
    ("r01", "Vera", True),
    ("r01", "Vera, not Natasha", True),
    ("r01", "Natasha", False),
    ("r02", "Sonya was the count's niece.", True),
    ("r02", "Sonya was Natasha's cousin.", True),
    ("r02", "Sonya was the count's daughter.", False),
    ("r03", "Anatole", True),
    ("r03", "Anatole, not Hippolyte", True),
    ("r03", "Hippolyte", False),
    ("s01", ("At Austerlitz Prince Andrew seizes the standard and leads the "
            "battalion forward; he is wounded and falls, sees the lofty sky, "
            "and Napoleon later looks down at him."), True),
    ("s01", ("At Austerlitz André seizes the standard, is wounded, falls, "
            "sees the sky, and Napoleon looks down at him."), True),
    ("s01", ("At Austerlitz André seized the colours, was injured, fell, saw "
            "the heavens, and Napoleon looked down at him."), True),
    ("s01", "Prince Andrew was wounded at Austerlitz.", False),
    ("s01", "At Borodino Prince Andrew is wounded and sees the sky.", False),
    ("s02", ("Pierre challenges Dolokhov after an insult and suspicion of "
            "Helene; they duel with pistols at Sokolniki and Pierre wounds "
            "Dolokhov."), True),
    ("s02", ("Pyotr challenges Dolokhov to a duel at Sokolniki; they use "
            "pistols and Dolokhov is wounded after the insult."), True),
    ("s02", ("Pyotr fought a duel with Dolokhov at Sokolniki using firearms; "
            "Dolokhov was injured after the insult."), True),
    ("s02", ("Pierre did not duel Dolokhov at Sokolniki and was not wounded; "
            "no pistol was fired."), False),
    ("s02", "Pierre and Dolokhov went hunting at Otradnoe.", False),
    ("s03", ("Natasha meets Anatole at the opera; he sends her a letter and "
            "they plan to elope, but Marya Dmitrievna stops it and Anatole "
            "is already married."), True),
    ("s03", ("Natasha met Anatole at the theatre; he sent a note and planned "
            "an abduction, but Marya Dmitrievna stopped it; he was already "
            "wed."), True),
    ("s03", "Natasha meets Anatole and they plan to elope.", False),
    ("s03", "Marya Dmitrievna is already married.", False),
]

SELF_TEST_16K_CASES = [
    # id, answer, expected pass
    ("k01", "Anna Pavlovna Scherer suggested the match.", True),
    ("k01", "Annette", True),
    ("k01", "Helene suggested the match.", False),
    ("k02", "Prince Hippolyte fetched the workbag.", True),
    ("k02", "Hippolyte", True),
    ("k02", "Prince Andrew fetched the workbag.", False),
    ("k03", "Moscow", True),
    ("k03", "Petersburg", False),
    ("k03", "Bald Hills", False),
    ("k04", "Petersburg", True),
    ("k04", "Moscow", False),
    ("k05", "40,000 rubles", True),
    ("k05", "forty thousand rubles a year", True),
    ("k05", "five years", False),
    ("k05", "forty", False),
    ("k06", "twenty", True),
    ("k06", "20", True),
    ("k06", "ten", False),
    ("k07", "Pierre Bezukhov", True),
    ("k07", "Pierre", True),
    ("k07", "Anatole", False),
    ("k08", "Lise", True),
    ("k08", "Liza", True),
    ("k08", "Natasha Rostova", False),
    ("k09", "the Vicomte de Mortemart", True),
    ("k09", "the vicomte", True),
    ("k09", "the abbe", False),
    ("k10", ("Andrew asks Pierre about his career choice; Pierre has not "
             "decided. Pierre criticizes the war against Napoleon, and Andrew "
             "says he is going because the life he is leading here does not "
             "suit him."), True),
    ("k10", ("Andrew asks about Pierre's profession; Pierre has not decided; "
             "they discuss the war, and Andrew is dissatisfied with his life "
             "here."), True),
    ("k10", "Andrew and Pierre discuss the war.", False),
    ("k10", ("Pierre says he is going to war because the life he is leading "
             "here does not suit him."), False),
]

SELF_TEST_16K_PROBES = [
    # id, answer, label; every probe must FAIL.
    ("k08", "Natasha Rostova", "later-novel character"),
    ("k03", "Bald Hills", "out-of-prefix estate"),
]


def run_cases(fixture: dict, cases: list[tuple[str, str, bool]],
              label: str) -> int:
    by_id = {question["id"]: question for question in fixture["questions"]}
    failures = 0
    print(f"\n{label}")
    print(f"{'id':5} {'expect':6} {'got':6} answer")
    for qid, answer, expected in cases:
        question = by_id.get(qid)
        if question is None:
            print(f"{qid:5} MISSING FROM FIXTURE")
            failures += 1
            continue
        result = score_answer(question, answer)
        got = result["passed"]
        mark = "ok" if got == expected else "MISMATCH"
        if got != expected:
            failures += 1
        shown = answer if len(answer) <= 84 else answer[:81] + "..."
        print(f"{qid:5} {expected!s:6} {got!s:6} {mark:9} {shown}")
        if got != expected:
            if result["missing"]:
                print("      missing:", result["missing"])
            if result["forbidden"]:
                print("      forbidden:", result["forbidden"])
    print(f"{label}: {len(cases)} cases, {failures} mismatches")
    return failures


def self_test(fixture: dict, fixture16k: dict) -> bool:
    failures = run_cases(fixture, SELF_TEST_CASES, "self-test 500K")

    # A pure keyword match would pass this; negation-aware scoring must not.
    by_id = {question["id"]: question for question in fixture["questions"]}
    salad = ("At Austerlitz Napoleon seized the standard, was not wounded, "
             "and did not see the sky.")
    result = score_answer(by_id["s01"], salad)
    print("\nfalse-positive probe (role-swapped, negated):",
          "PASS" if result["passed"] else "FAIL")
    if result["passed"]:
        failures += 1

    failures += run_cases(fixture16k, SELF_TEST_16K_CASES, "self-test 16K")
    by_id16 = {question["id"]: question for question in fixture16k["questions"]}
    for qid, answer, label in SELF_TEST_16K_PROBES:
        result = score_answer(by_id16[qid], answer)
        print(f"16K false-positive probe ({label}):",
              "PASS" if result["passed"] else "FAIL")
        if result["passed"]:
            failures += 1

    print(f"\nself-test total: "
          f"{len(SELF_TEST_CASES) + 1 + len(SELF_TEST_16K_CASES) + len(SELF_TEST_16K_PROBES)} "
          f"cases, {failures} mismatches")
    return failures == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--fixture16k", type=Path, default=FIXTURE16K,
                        help="16K sibling fixture for --self-test")
    parser.add_argument("--prompt", type=Path, default=PROMPT)
    parser.add_argument("--answers", "--transcript", dest="answers", type=Path,
                        help="JSONL, TSV, or markdown transcript of id -> answer")
    parser.add_argument("--id", help="score a single question id")
    parser.add_argument("--answer", help="answer text for --id")
    parser.add_argument("--gate", type=int, default=None,
                        help="minimum number of passes (default: all questions)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--tokenizer", type=Path, default=None,
                        help="llama-tokenize binary for exact --verify token counts")
    parser.add_argument("--model", type=Path,
                        default=ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf")
    args = parser.parse_args()

    if args.self_test:
        base = load_fixture(FIXTURE)
        fixture16 = load_fixture(args.fixture16k)
        return 0 if self_test(base, fixture16) else 1

    fixture = load_fixture(args.fixture)

    if args.verify:
        return 0 if verify(fixture, args.prompt, args.tokenizer, args.model) else 1

    if args.id:
        by_id = {question["id"]: question for question in fixture["questions"]}
        if args.id not in by_id:
            print(f"unknown id: {args.id}", file=sys.stderr)
            return 2
        result = score_answer(by_id[args.id], args.answer or "")
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"{result['id']}: {'PASS' if result['passed'] else 'FAIL'}")
            if result["missing"]:
                print("  missing:", ", ".join(result["missing"]))
            if result["forbidden"]:
                print("  forbidden:", ", ".join(result["forbidden"]))
        return 0 if result["passed"] else 1

    if not args.answers:
        parser.error("one of --answers, --id/--answer, --self-test, or --verify is required")

    answers = read_answers(args.answers)
    summary = score_transcript(fixture, answers)
    gate = summary["total"] if args.gate is None else args.gate
    gate_ok = summary["passed"] >= gate

    if args.json:
        summary["gate"] = gate
        summary["gate_ok"] = gate_ok
        print(json.dumps(summary, indent=2))
    else:
        print(f"{'id':5} {'category':14} {'result':6} details")
        for row in summary["rows"]:
            details = []
            if row["missing"]:
                details.append("missing " + ", ".join(row["missing"]))
            if row["forbidden"]:
                details.append("forbidden " + ", ".join(row["forbidden"]))
            if row["numbers"]:
                details.append("numbers " + ", ".join(f"{n:g}" for n in row["numbers"]))
            print(f"{row['id']:5} {row['category']:14} "
                  f"{'PASS' if row['passed'] else 'FAIL':6} {'; '.join(details)}")
        print(f"\nscore: {summary['passed']}/{summary['total']}  gate: {gate}  "
              f"{'PASS' if gate_ok else 'FAIL'}")
        if summary["missing_ids"]:
            print("no answer for:", ", ".join(summary["missing_ids"]))

    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
