"""Build the 32K retrieval fixture from the real document prefix.

The needles are synthetic facts inserted into real text. Prompt contents stay in
fixtures/ and are git-ignored; only the hashes and the question list are committed.
"""
from pathlib import Path
import json

fixtures = Path(__file__).resolve().parents[1] / "fixtures"
book = (fixtures / "prompt-32k.txt").read_text(encoding="utf-8")
marker = "\n\nWrite a detailed, accurate summary of the document above."
if marker in book:
    book = book.split(marker, 1)[0]

needles = [
    (0.05, "The Obsidian Vault access code is 7391. A forged note nearby lists 7392."),
    (0.25, "The courier's name is Maksim Orlov. He carries the sealed letter."),
    (0.50, "The sealed letter is marked with a silver wolf. Another letter bears a bronze wolf."),
    (0.75, "The rendezvous is at the old mill on Thursday. The mill is closed on Friday."),
    (0.95, "The password for the second gate is 4826. The first gate uses 4827."),
]

parts = []
last = 0
for frac, text in needles:
    pos = int(len(book) * frac)
    nl = book.find("\n", pos)
    if nl < 0:
        nl = len(book)
    parts.append(book[last:nl])
    parts.append("\n\n" + text + "\n\n")
    last = nl
parts.append(book[last:])
prefix = "".join(parts) + "\n\nAnswer the following question with a short exact answer.\nQuestion: "
(fixtures / "retrieval-32k-prefix.txt").write_text(prefix, encoding="utf-8", newline="\n")

questions = [
    {"id": "needle-05", "category": "single-needle", "q": "What is the Obsidian Vault access code?"},
    {"id": "needle-25", "category": "single-needle", "q": "What is the courier's name?"},
    {"id": "needle-50", "category": "single-needle", "q": "What marking is on the sealed letter?"},
    {"id": "needle-75", "category": "single-needle", "q": "Where and on what day is the rendezvous?"},
    {"id": "needle-95", "category": "single-needle", "q": "What is the password for the second gate?"},
    {"id": "distractor-code", "category": "hard-distractor", "q": "Which code is the real Obsidian Vault code: 7391 or 7392?"},
    {"id": "distractor-wolf", "category": "hard-distractor", "q": "Is the sealed letter marked with a silver wolf or a bronze wolf?"},
    {"id": "multihop-courier-letter", "category": "multi-hop", "q": "What marking is on the letter carried by Maksim Orlov?"},
    {"id": "real-document", "category": "real-document", "q": "Who is the author of the document above?"},
]
(fixtures / "retrieval-questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
print("prefix_chars", len(prefix), "questions", len(questions))
