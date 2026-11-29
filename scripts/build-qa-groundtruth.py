"""Build fixtures/qa-groundtruth-500k.json from the real 500K prompt.

Every passage is located by a unique start marker and an end marker after
it, then copied byte-for-byte from ``fixtures/prompt-500k.txt``.  The script
refuses to build if a marker is missing or ambiguous.

Token positions are exact prefix counts from ``llama-tokenize`` when the
binary and model are present; otherwise the script records a labelled
character-proportional estimate.  CPU only.

Usage:
    python scripts/build-qa-groundtruth.py
    python scripts/build-qa-groundtruth.py --no-tokenize
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "fixtures" / "prompt-500k.txt"
OUT = ROOT / "fixtures" / "qa-groundtruth-500k.json"
TOKENIZER = ROOT / "build" / "llama-b12810-xkv" / "build-vulkan" / "bin" / "llama-tokenize.exe"
MODEL = ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"

# (id, category, question, answer, answer_rule, match, passage markers)
# A marker pair is (start, end); the passage runs from the first character of
# start through the last character of end.  start must occur exactly once.
QUESTIONS = [
    (
        "n01", "named-action",
        "Who agreed to be Dolokhov's second in his duel with Pierre Bezukhov?",
        "Nikolai (Nicholas) Rostov",
        ("The passage says 'Rostov agreed to be Dolokhov's second'; the same "
        "chapter identifies Nicholas Rostov at the club and Nesvitski as "
        "Bezukhov's second."),
        {"kind": "text", "all_of": [["rostov"]], "none_of": ["nesvitski"]},
        [("Despite Denisov's request", "Bezukhov's second.")],
    ),
    (
        "n02", "named-action",
        ("Who comes to Princess Mary in a black dress and weepers and kisses "
        "her head?"),
        "Mademoiselle Bourienne",
        ("The passage says: 'It was Mademoiselle Bourienne in a black dress "
        "and weepers. She softly approached Princess Mary, sighed, kissed "
        "her, and immediately began to cry.'"),
        {"kind": "text",
         "all_of": [["mademoiselle bourienne", "bourienne"]],
         "none_of": []},
        [("Someone spoke her name in a soft and tender voice",
          "immediately began to cry.")],
    ),
    (
        "n03", "named-action",
        "Who had hung the little gold icon round Prince Andrew's neck?",
        "Princess Mary",
        ("The passage says the little gold icon was one 'Princess Mary had "
        "hung round her brother's neck'."),
        {"kind": "text",
         "all_of": [["princess mary", "mary bolkonskaya",
                     "maria bolkonskaya", "mary"]],
         "none_of": []},
        [("The soldiers who had carried Prince Andrew", "return the holy image.")],
    ),
    (
        "n04", "named-action",
        "Who finally caught the old wolf after Karay failed to hold it?",
        "Daniel",
        ("The passage describes Daniel galloping up, falling on the wolf, and "
        "seizing her by the ears."),
        {"kind": "text", "all_of": [["daniel"]], "none_of": []},
        [("Nicholas neither saw nor heard Daniel", "set his foot on the wolf's neck.")],
    ),
    (
        "n05", "named-action",
        ("Who intercepted Anatole's note to Natasha and locked Natasha in her "
        "room?"),
        "Marya Dmitrievna (Akhrosimova)",
        ("The passage names Marya Dmitrievna as the person who intercepts the "
        "note, reads it, and locks Natasha in."),
        {"kind": "text",
         "all_of": [["marya dmitrievna", "mary dmitrievna", "akhrosimova"]],
         "none_of": []},
        [("Marya Dmitrievna, having found Sonya weeping", "await the abductors.")],
    ),
    (
        "p01", "place",
        "In which place did Pierre and Dolokhov fight their duel?",
        "Sokolniki (forest)",
        ("The passage says Pierre and Nesvitski drove to the Sokolniki forest "
        "and found Dolokhov, Denisov, and Rostov there."),
        {"kind": "text", "all_of": [["sokolniki"]],
         "none_of": ["otradnoe", "bald hills", "povarskaya"]},
        [("Next day, at eight in the morning", "Rostov already there.")],
    ),
    (
        "p02", "place",
        "On which street was the Rostovs' Moscow house?",
        "Povarskaya Street",
        "The passage places Countess Rostova's big house on the Povarskaya.",
        {"kind": "text", "all_of": [["povarskaya"]],
         "none_of": ["otradnoe", "bald hills", "sokolniki"]},
        [("bringing visitors to the Countess Rostova's big house",
          "so well known to all Moscow.")],
    ),
    (
        "p03", "place",
        ("What was the name of the Rostovs' country estate where Prince "
        "Andrew visited Count Ilya Rostov in 1809?"),
        "Otradnoe",
        ("The passage says Prince Andrew was driving in the grounds of the "
        "Rostovs' house at Otradnoe."),
        {"kind": "text", "all_of": [["otradnoe"]],
         "none_of": ["bald hills", "povarskaya", "sokolniki"]},
        [("Prince Andrew, depressed and preoccupied", "house at Otradnoe.")],
    ),
    (
        "p04", "place",
        "What was the name of Prince Nicholas Bolkonski's country estate?",
        "Bald Hills",
        ("The passage identifies Bald Hills as Prince Nicholas Andreevich "
        "Bolkonski's estate."),
        {"kind": "text", "all_of": [["bald hills"]],
         "none_of": ["otradnoe", "povarskaya", "sokolniki"]},
        [("At Bald Hills, Prince Nicholas Andreevich Bolkonski's estate",
          "daily expected")],
    ),
    (
        "p05", "place",
        ("At which post station was Pierre stranded on his way to Petersburg "
        "after the duel?"),
        "Torzhok",
        ("The passage says Pierre waited at the Torzhok post station because "
        "the postmaster would not supply horses."),
        {"kind": "text", "all_of": [["torzhok"]],
         "none_of": ["sokolniki", "otradnoe", "bald hills"]},
        [("After his interview with his wife Pierre left for Petersburg.",
          "Pierre was obliged to wait.")],
    ),
    (
        "num01", "numeric",
        "How many children had Countess Rostova had?",
        "twelve",
        ("The passage says she was worn out with childbearing--'she had had "
        "twelve'."),
        {"kind": "numeric", "numeric": 12, "unit": "children"},
        [("The countess was a woman of about forty-five", "she had had twelve.")],
    ),
    (
        "num02", "numeric",
        ("How old was Natasha when her mother said, 'At your age I was "
        "married'?"),
        "sixteen",
        ("The countess says: 'Natasha, you are sixteen. At your age I was "
        "married.'"),
        {"kind": "numeric", "numeric": 16, "unit": "years"},
        [('"Natasha, you are sixteen.', "At your age I was married.")],
    ),
    (
        "num03", "numeric",
        "How many days after the little princess's death was she buried?",
        "three",
        ("The passage begins: 'Three days later the little princess was "
        "buried'."),
        {"kind": "numeric", "numeric": 3, "unit": "days"},
        [("Three days later the little princess was buried",
          "give her the farewell kiss.")],
    ),
    (
        "num04", "numeric",
        "How much did Nicholas Rostov owe Dolokhov after the card game?",
        "43,000 rubles",
        ("Dolokhov says 'You owe forty-three thousand, Count'; the score is "
        "also called 'the fateful sum of forty-three thousand'."),
        {"kind": "numeric", "numeric": 43000, "unit": "rubles"},
        [('"You owe forty-three thousand, Count,"', "rose from the table.")],
    ),
    (
        "r01", "relationship",
        "Which of the Rostov daughters was the elder?",
        "Vera",
        ("The passage calls Vera 'the handsome elder daughter, Countess "
        "Vera'."),
        {"kind": "text", "all_of": [["vera"]], "none_of": []},
        [('"Yes, I was brought up quite differently,"',
          "Countess Vera, with a smile.")],
    ),
    (
        "r02", "relationship",
        "What was Sonya's relationship to the Rostov family?",
        "She was the count's niece (Natasha's cousin).",
        "The passage calls Sonya 'the count's fifteen-year-old niece'.",
        {"kind": "text", "all_of": [["niece", "cousin"]], "none_of": []},
        [("Meanwhile the younger generation: Boris", "his youngest boy")],
    ),
    (
        "r03", "relationship",
        "Which of Prince Vasili Kuragin's sons was the younger?",
        "Anatole",
        ("The passage calls Anatole 'your youngest' in Anna Pavlovna's speech "
        "to Prince Vasili; his brother is Hippolyte."),
        {"kind": "text", "all_of": [["anatole"]], "none_of": []},
        [("I don't\nspeak of Anatole, your youngest.", "your youngest.")],
    ),
    (
        "s01", "summary",
        "Summarize what happens to Prince Andrew at the battle of Austerlitz.",
        ("Andrew seizes the standard and leads the battalion forward; he is "
        "hit and falls, sees the lofty sky, and Napoleon later looks down at "
        "him."),
        ("Rubric: Austerlitz, Andrew/Bolkonski, standard/flag, wound/fall, "
        "sky, Napoleon.  All six must appear."),
        {"kind": "rubric",
         "all_of": [["austerlitz"], ["andrew", "bolkonski"],
                    ["standard", "flag", "banner", "colors", "colours"],
                    ["wound", "wounded", "wounds", "wounding", "hit",
                     "fell", "falling", "bleeding", "struck", "strike",
                     "injured", "injury"],
                    ["sky", "heavens"], ["napoleon", "bonaparte"]],
         "none_of": []},
        [
            ("Hurrah!\" shouted Prince Andrew", "ran on with the battalion."),
            ("In the highest army circles from midday on the nineteenth",
             "Austerlitz was fought."),
            ("But Prince Andrew did not see how it ended.", "fell on his back."),
            ("Above him there was now nothing but the sky", "Thank God!...\""),
            ("was Napoleon--his hero--but at that moment Napoleon seemed",
             "clouds flying over it."),
        ],
    ),
    (
        "s02", "summary",
        ("Summarize the duel between Pierre and Dolokhov and its immediate "
        "cause."),
        ("Pierre challenges Dolokhov after an insult and suspicion of Helene's "
        "guilt; they fight with pistols at Sokolniki, and Pierre wounds "
        "Dolokhov."),
        ("Rubric: Pierre, Dolokhov, duel, Sokolniki, pistol, blood/wound, and "
        "a cause (insult or Helene/wife/guilt).  All seven must appear."),
        {"kind": "rubric",
         "all_of": [["pierre"], ["dolokhov"], ["duel"], ["sokolniki"],
                    ["pistol", "pistols", "firearm", "firearms", "gun", "guns",
                     "shot"],
                    ["blood", "bloody", "bleeding", "bled",
                     "wound", "wounded", "wounds", "wounding", "hit",
                     "injured", "injury"],
                    ["insult", "wife", "helene", "guilt", "unfaithful"]],
         "none_of": []},
        [
            ("At the very instant he did this", "Bezukhov's second."),
            ("Next day, at eight in the morning", "Rostov already there."),
            ("When all was ready, the sabers stuck in the snow",
             "began asking about the working of the\ntrigger"),
            ("He was pressing one hand to his left side", "His left hand was bloody"),
        ],
    ),
    (
        "s03", "summary",
        ("Summarize the Natasha-Anatole episode: how they meet, what they plan, "
        "and why it fails."),
        ("Natasha meets Anatole at the opera; he sends her a letter and they "
        "plan to elope, but Marya Dmitrievna stops it and Anatole is already "
        "married."),
        ("Rubric: Natasha, Anatole, opera/theatre, letter/note, elopement, "
        "Marya Dmitrievna, already married.  All seven must appear."),
        {"kind": "rubric",
         "all_of": [["natasha"], ["anatole"],
                    ["opera", "theatre", "theater"], ["letter", "note"],
                    ["elope", "elopement", "run away", "carry her off",
                     "abduct", "abduction", "kidnap", "kidnapping",
                     "carry off", "carried her off", "carried off",
                     "carrying off"],
                    ["marya dmitrievna", "mary dmitrievna", "akhrosimova"],
                    ["married", "wed", "wedded"]],
         "none_of": []},
        [
            ("That evening the Rostovs went to the Opera", "had taken a box."),
            ("Let me introduce my brother to you", "sat down beside her"),
            ("He would steal her away and", "carry her off to the ends of the earth."),
            ("On returning late in the evening Sonya went to Natasha's room",
             "beside her lay Anatole's letter."),
            ("Marya Dmitrievna, having found Sonya weeping", "await the abductors."),
            ("who was already\nsecretly married", "agree to run away with him"),
        ],
    ),
]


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
        passages.append({"offset": offset, "text": prompt[offset:stop]})
    return passages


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
            raise SystemExit("cannot parse token count:\n" + proc.stdout[-2000:])
        return int(match.group(1))
    finally:
        path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-tokenize", action="store_true",
                        help="use a char-proportional estimate instead of llama-tokenize")
    args = parser.parse_args()

    prompt = PROMPT.read_text(encoding="utf-8")
    use_tokenizer = (not args.no_tokenize and TOKENIZER.exists()
                     and MODEL.exists())
    questions = []
    for qid, category, question, answer, rule, match, markers in QUESTIONS:
        passages = extract(prompt, qid, markers)
        offset = passages[0]["offset"]
        if use_tokenizer:
            tokens = token_count(prompt[:offset], TOKENIZER, MODEL)
            method = "llama-tokenize prefix count"
        else:
            tokens = round(offset / len(prompt) * 499995)
            method = "char-proportional estimate"
        questions.append({
            "id": qid,
            "category": category,
            "question": question,
            "answer": answer,
            "answer_rule": rule,
            "match": match,
            "passages": passages,
            "depth": offset / len(prompt),
            "token_position": tokens,
            "token_position_method": method,
        })
        print(
            f"{qid:5} {category:14} offset={offset:>8,} "
            f"depth={offset / len(prompt):6.2%} tokens={tokens:>7,} "
            f"passages={len(passages)}"
        )

    fixture = {
        "schema": "inkling-qa-groundtruth-v1",
        "name": "war-and-peace-500k",
        "created": "2026-11-29",
        "prompt": "fixtures/prompt-500k.txt",
        "prompt_chars": len(prompt),
        "prompt_tokens": 499995,
        "selection": {
            "source": "Project Gutenberg eBook #2600, Maude translation, as "
                      "shipped in fixtures/prompt-500k.txt",
            "coverage": "Books One through Ten, ending mid-Book Ten; the "
                        "prompt does not contain Borodino, Andrei's death, or "
                        "the epilogue.",
            "categories": {
                "named-action": 5,
                "place": 5,
                "numeric": 4,
                "relationship": 3,
                "summary": 3,
            },
            "method": "Each passage is located by a unique start marker and "
                      "an end marker after it, then copied verbatim.  The "
                      "expected answer must occur in the passage; summary "
                      "rubrics must have every conjunct represented.",
            "anti_memorisation": "Questions favour low-salience specifics "
                                 "(a second, a mourner at the very end, an "
                                 "icon, a huntsman, a post station, an exact "
                                 "debt) over title-level facts.  The three "
                                 "summary questions are the weakest against a "
                                 "pretrained model and are scored only as a "
                                 "rubric, not as proof of reading.",
        },
        "questions": questions,
    }
    OUT.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"\nwrote {OUT} ({OUT.stat().st_size:,} bytes, {len(questions)} questions)")
    if not use_tokenizer:
        print("NOTE: token positions are estimates; rerun with llama-tokenize for exact counts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
