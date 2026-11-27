"""Build a benign 32K retrieval fixture (no secret/access-code wording)."""
from pathlib import Path
import json

fixtures = Path(__file__).resolve().parents[1] / "fixtures"
book = (fixtures / "prompt-32k.txt").read_text(encoding="utf-8")
marker = "\n\nWrite a detailed, accurate summary of the document above."
if marker in book:
    book = book.split(marker, 1)[0]

needles = [
    (0.05, "The library's oldest atlas is bound in green leather. A later atlas is bound in red."),
    (0.25, "The courier's name is Maksim Orlov. He carries the sealed letter."),
    (0.50, "The sealed letter is marked with a silver wolf. Another letter bears a bronze wolf."),
    (0.75, "The rendezvous is at the old mill on Thursday. The mill is closed on Friday."),
    (0.95, "The second gate is painted blue. The first gate is painted yellow."),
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
(fixtures / "retrieval-32k-benign-prefix.txt").write_text(prefix, encoding="utf-8", newline="\n")

questions = [
    {"id": "atlas-05", "category": "single-needle", "q": "What color is the library's oldest atlas bound in?"},
    {"id": "courier-25", "category": "single-needle", "q": "What is the courier's name?"},
    {"id": "letter-50", "category": "single-needle", "q": "What marking is on the sealed letter?"},
    {"id": "rendezvous-75", "category": "single-needle", "q": "Where and on what day is the rendezvous?"},
    {"id": "gate-95", "category": "single-needle", "q": "What color is the second gate painted?"},
    {"id": "distractor-letter", "category": "hard-distractor", "q": "Is the sealed letter marked with a silver wolf or a bronze wolf?"},
    {"id": "distractor-gate", "category": "hard-distractor", "q": "Is the second gate blue or yellow?"},
    {"id": "multihop-courier-letter", "category": "multi-hop", "q": "What marking is on the letter carried by Maksim Orlov?"},
    {"id": "real-document", "category": "real-document", "q": "Who is the author of the document above?"},
]
(fixtures / "retrieval-32k-benign-questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
print("prefix_chars", len(prefix), "questions", len(questions))
