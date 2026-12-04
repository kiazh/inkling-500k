"""Adversarial audit of the 500K QA harness (CPU only, no engine changes).

Reads the fixture, the assembled document, and the raw serve transcripts and
emits (a) a per-question table with verbatim passage positions, the model's
decisive span, the machine verdict and a hand-adjudicated verdict, and (b) the
truncation arithmetic from each transcript footer.

The hand adjudication is a *reading* of the raw output, not a new measurement.
Every adjudicated cell carries a quote that is asserted to be present verbatim
in the parsed answer, so the reader can check it against the transcript.

Usage:
    python scripts/qa_audit_500k.py
    python scripts/qa_audit_500k.py --json results/raw/quality-500k/qa-audit.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "fixtures" / "prompt-500k.txt"
FIX16 = ROOT / "fixtures" / "qa-gt16k.json"
FIX500 = ROOT / "fixtures" / "qa-groundtruth-500k.json"

RUNS = {
    "c30": ROOT / "results/raw/quality-500k/c30-500k.md",
    "srv30": ROOT / "results/raw/quality-500k/srv30-500k-16kfixture.md",
    "srv30_20q": ROOT / "results/raw/qa-500k/qa-500k-dense-srv30-s11400714819323198485.txt",
    "q16d3": ROOT / "results/raw/k9-apply/qa-q4-old-16k.md",
    "q16d2": ROOT / "results/raw/k9-apply/qa-q4-16k.md",
    "c7": ROOT / "results/raw/quality-500k/c7-128k.md",
    # Same q16d3 checkpoint, current binaries (docs/autonomous-log.md 16K gate).
    "q16d3_now": ROOT / "results/raw/v2fix/control-q16d3-s1.md",
    "q16d3_hi": ROOT / "results/raw/v2fix/hi-q16d3-s1.md",
    "q16d5_s1": ROOT / "results/raw/v2fix/qa16k-q4d0s-s1.md",
    "q16d5_s2": ROOT / "results/raw/v2fix/qa16k-q4d0s-s2.md",
    "q16d5_s3": ROOT / "results/raw/v2fix/qa16k-q4d0s-s3.md",
}

# (run, id) -> dict(verdict, cat, quote, note).  verdict is the adjudicated
# pass/fail; cat is a/b/c/d for a failure (or for a mis-scored pass:
# "b+" = scorer false positive).  Absent cells inherit the machine verdict.
ADJ = {
    # --- 16K fixture served at 500K, v2 prefill (c30) ---
    ("c30", "k01"): dict(v=False, cat="c",
        quote="Actually Anna Mikhaylovna was the one who suggested it.",
        note="asserts Anna Mikhaylovna; 'Anna PavPavlovna Scherer' appears only in the ramble"),
    ("c30", "k02"): dict(v=True, cat="b",
        quote="Prince HipHippoly hip-hipHip poly HiphipPoly Kuragin",
        note="correct Kuragin son; 'Hippolyte' is stutter-truncated, boundary regex rejects it"),
    ("c30", "k03"): dict(v=True, cat="",
        quote="So the answer is Moscow",
        note=""),
    ("c30", "k04"): dict(v=True, cat="",
        quote="takes place in Petersburg",
        note=""),
    ("c30", "k05"): dict(v=True, cat="",
        quote="forty thousand rubles a year",
        note=""),
    ("c30", "k07"): dict(v=True, cat="",
        quote="Count Pierre BesBesBezuk",
        note="name stuttered but Pierre asserted"),
    ("c30", "k09"): dict(v=True, cat="",
        quote="The vicomte (Mor Mortem",
        note="Vicomte asserted, Mortemart truncated"),
    ("c30", "k08"): dict(v=False, cat="b+",
        quote="Princess Mary is the only plausible wife",
        note="false PASS: 'Lise' occurs only in a quoted name list; asserted answer is Mary"),
    # --- 16K fixture served at 500K, old prefill (srv30) ---
    ("srv30", "k01"): dict(v=False, cat="c",
        quote="Princess Anna Mik DruDrubet",
        note="wrong Anna (Mikhaylovna/Drubetskaya)"),
    ("srv30", "k02"): dict(v=False, cat="c",
        quote="is not explicitly stated in the passage",
        note="explicitly declines; no Hippolyte"),
    ("srv30", "k03"): dict(v=False, cat="c",
        quote="Anatole Kuragin's house near Moscow",
        note="'Moscow' only in 'Anatole Kuragin's house near Moscow'; never asserts it as the place of Bezukhov's death"),
    ("srv30", "k04"): dict(v=True, cat="",
        quote="house in Petersburg",
        note="self-corrects from 'Bald Hill' to Petersburg"),
    ("srv30", "k05"): dict(v=True, cat="",
        quote="forty thousand rubles a year",
        note=""),
    ("srv30", "k06"): dict(v=True, cat="",
        quote="around age twenty",
        note=""),
    ("srv30", "k07"): dict(v=True, cat="",
        quote="the emigrant Pierre Besouff",
        note=""),
    ("srv30", "k09"): dict(v=True, cat="",
        quote="The Vicomte said the duc",
        note=""),
    ("srv30", "k08"): dict(v=False, cat="c",
        quote="only listed wife in the text is **Natasha",
        note="says Natasha; Lise never appears"),
    # --- 500K fixture, 20Q (srv30) ---
    ("srv30_20q", "n01"): dict(v=False, cat="b+",
        quote="NesNesvitski agreed to do for DoLokhov",
        note="false PASS: asserts Nesvitski (the none_of distractor); 'Rostov' appears later in the ramble"),
    ("srv30_20q", "n02"): dict(v=True, cat="",
        quote="Mademoiselle Bourienne in black dress",
        note=""),
    ("srv30_20q", "n03"): dict(v=True, cat="",
        quote="Prin Princess Mary",
        note=""),
    ("srv30_20q", "r03"): dict(v=True, cat="",
        quote="the Anatole, your younger son",
        note="quotes the passage's identification"),
    ("srv30_20q", "n04"): dict(v=False, cat="c",
        quote="no one actually managed to capture or kill Old Wolf",
        note="denies the event; Daniel never appears"),
    ("srv30_20q", "n05"): dict(v=False, cat="c",
        quote="Mary Anna MikHay hay loving mik HayloMikhaylovna DruDrubetskaya",
        note="confuses Marya Dmitrievna with Anna Mikhaylovna Drubetskaya"),
    ("srv30_20q", "p01"): dict(v=False, cat="c",
        quote="near Otradnoe",
        note="Otradnoe/Bald Hills are the forbidden distractors; no Sokolniki"),
    ("srv30_20q", "p02"): dict(v=False, cat="c",
        quote="Konyusheny Street",
        note="Konyusheny is Marya Dmitrievna's street; the Rostov house is on the Povarskaya"),
    ("srv30_20q", "p03"): dict(v=False, cat="c",
        quote="in Moscow and OtradOTradnoe",
        note="names Otradnoe only inside a stutter and then hedges with Moscow/Bald Hills"),
    ("srv30_20q", "p04"): dict(v=False, cat="c",
        quote="Bo Gu Charov",
        note="asserts Bogucharovo; 'Bald Hill' appears only as a question"),
    ("srv30_20q", "p05"): dict(v=False, cat="c",
        quote="I can summarize it as follows",
        note="summarises the wrong scene; Torzhok never appears"),
    ("srv30_20q", "num01"): dict(v=False, cat="c",
        quote="He had daughters VerVera (eldest eldest)",
        note="answers the elder-daughter question; 12 never appears"),
    ("srv30_20q", "num02"): dict(v=False, cat="c",
        quote="verify a precise date from this passage alone",
        note="no 16"),
    ("srv30_20q", "num03"): dict(v=False, cat="c",
        quote="verify a precise day count",
        note="no 3"),
    ("srv30_20q", "num04"): dict(v=False, cat="c",
        quote="The text does not state a specific sum",
        note="no 43,000"),
    ("srv30_20q", "r01"): dict(v=True, cat="b",
        quote="Princess VerVera was the elder",
        note="correct answer; stutter-glued 'VerVera' defeats the boundary regex"),
    ("srv30_20q", "r02"): dict(v=False, cat="c",
        quote="it is not spelled out explicitly as a legal marriage",
        note="says little sister; no niece/cousin"),
    ("srv30_20q", "s01"): dict(v=False, cat="c",
        quote="Prince Andrew bolBolbol BolAndrew is in the middle of battle",
        note="no Austerlitz, standard, or sky"),
    ("srv30_20q", "s02"): dict(v=False, cat="c",
        quote="The immediate cause was his wife's suspected guilt",
        note="cause present; no Sokolniki, pistol, or wound (3 of 7 conjuncts)"),
    ("srv30_20q", "s03"): dict(v=False, cat="c",
        quote="They first become intimate in Peters Petersburg/Moscow society",
        note="no opera/theatre, letter/note, or Marya Dmitrievna (3 of 7 conjuncts)"),
}


def load_scorer():
    path = ROOT / "scripts" / "qa-groundtruth.py"
    spec = importlib.util.spec_from_file_location("qa_gt", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qa_gt"] = mod
    spec.loader.exec_module(mod)
    return mod


def section_footers(raw: str) -> dict:
    """id -> (question_tokens, answer_tokens, end_pos, max_keys) from a transcript."""
    out = {}
    parts = re.split(r"(?m)^##\s+(\S+)\s+[-\u2014]\s+", raw)
    for i in range(1, len(parts), 2):
        qid, body = parts[i], parts[i + 1]
        qm = re.search(r"- question (\d+) tokens, answer (\d+);", body)
        em = re.search(r"end pos (\d+)", body)
        if qm and em:
            out[qid] = (int(qm.group(1)), int(qm.group(2)), int(em.group(1)))
    return out


def ws_quote_present(answer: str, quote: str) -> bool:
    pat = r"\s+".join(re.escape(w) for w in quote.split())
    return re.search(pat, answer) is not None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path,
                    default=ROOT / "results/raw/quality-500k/qa-audit.json")
    args = ap.parse_args()

    qa = load_scorer()
    prompt = PROMPT.read_text(encoding="utf-8")
    f16 = qa.load_fixture(FIX16)
    f500 = qa.load_fixture(FIX500)
    n_doc = f500["prompt_tokens"]

    # Raw transcripts.  read_answers handles both markdown and TSV/JSONL.
    answers = {name: qa.read_answers(path) for name, path in RUNS.items()}
    raw = {name: path.read_text(encoding="utf-8") for name, path in RUNS.items()}
    footers = {name: section_footers(text) for name, text in raw.items()}

    doc_counts = {}
    for key, fixture in (("16k", f16), ("500k", f500)):
        for q in fixture["questions"]:
            for group in q["match"].get("all_of", []):
                for alt in group:
                    doc_counts[(key, q["id"], alt)] = prompt.lower().count(alt.lower())

    rows = []
    for fixture, fixture_name, run_names, ctx in (
        (f16, "16k", ("c30", "srv30"), n_doc),
        (f500, "500k", ("srv30_20q",), n_doc),
    ):
        for q in fixture["questions"]:
            qid = q["id"]
            passage = q["passages"][0]["text"]
            off = q["passages"][0]["offset"]
            present = prompt[off:off + len(passage)] == passage
            tok_end = q["passages"][-1].get("token_end", q["token_position"])
            distance = ctx - int(tok_end)
            row = {
                "id": qid,
                "category": q["category"],
                "expected": q["answer"],
                "passage_offset": off,
                "passage_present": present,
                "token_position": q["token_position"],
                "token_end": tok_end,
                "depth": off / len(prompt),
                "distance_to_query": distance,
                "doc_occurrences": {
                    alt: doc_counts[(fixture_name, qid, alt)]
                    for group in q["match"].get("all_of", [])
                    for alt in group
                },
                "cells": {},
            }
            for run in run_names:
                ans = answers[run].get(qid, "")
                scored = qa.score_answer(q, ans)
                adj = ADJ.get((run, qid), {})
                verdict = adj.get("v", scored["passed"])
                cat = adj.get("cat", "" if verdict == scored["passed"] else "c")
                quote_ok = True
                if adj.get("quote"):
                    quote_ok = ws_quote_present(ans, adj["quote"])
                row["cells"][run] = {
                    "answered": bool(ans),
                    "machine": scored["passed"],
                    "adjudicated": verdict,
                    "category": cat,
                    "missing": scored["missing"],
                    "forbidden": scored["forbidden"],
                    "numbers": scored["numbers"],
                    "quote": adj.get("quote", ""),
                    "quote_present": quote_ok,
                    "note": adj.get("note", ""),
                    "chars": len(ans),
                }
                if not quote_ok:
                    print(f"QUOTE MISS {run}/{qid}: {adj['quote']!r}", file=sys.stderr)
            rows.append(row)

    # Truncation arithmetic: end_pos == ctx + q_tokens + generated_tokens.
    trunc = []
    for run, ctx in (("c30", n_doc), ("srv30", n_doc), ("srv30_20q", n_doc),
                     ("q16d3", 16384), ("q16d2", 16384), ("c7", 131072)):
        for qid, (qt, at, end_pos) in footers.get(run, {}).items():
            trunc.append({
                "run": run, "id": qid, "ctx": ctx,
                "question_tokens": qt, "answer_tokens": at, "end_pos": end_pos,
                "implied_generated": end_pos - ctx - qt,
                "max_keys": (max(v[2] for k, v in footers[run].items()
                                 if k == qid) if False else None),
            })

    # max_keys is global per transcript, in the header.
    max_keys = {}
    for run, text in raw.items():
        m = re.search(r"- max_keys (\d+)", text)
        max_keys[run] = int(m.group(1)) if m else None
    for t in trunc:
        t["max_keys"] = max_keys[t["run"]]
        t["fits"] = t["end_pos"] <= t["max_keys"]

    # Scores.
    summary = {}
    for run in ("c30", "srv30", "srv30_20q", "q16d3", "q16d2", "c7",
                "q16d3_now", "q16d3_hi", "q16d5_s1", "q16d5_s2", "q16d5_s3"):
        ids = [r["id"] for r in rows if run in r["cells"]]
        machine = sum(r["cells"][run]["machine"] for r in rows if run in r["cells"])
        adj = sum(r["cells"][run]["adjudicated"] for r in rows if run in r["cells"])
        summary[run] = {"total": len(ids), "machine": machine, "adjudicated": adj}

    # Comparison scoreboard: the 16K fixture on every stored cell.
    comp = {}
    for run in ("q16d3", "q16d3_now", "q16d3_hi", "q16d5_s1", "q16d5_s2",
                "q16d5_s3", "q16d2", "c7", "c30", "srv30"):
        scored = qa.score_transcript(f16, answers[run])
        comp[run] = {
            "passed": scored["passed"],
            "total": scored["total"],
            "failed": [r["id"] for r in scored["rows"] if not r["passed"]],
        }
    scored20 = qa.score_transcript(f500, answers["srv30_20q"])
    comp["srv30_20q"] = {
        "passed": scored20["passed"],
        "total": scored20["total"],
        "failed": [r["id"] for r in scored20["rows"] if not r["passed"]],
    }

    out = {
        "prompt_chars": len(prompt),
        "prompt_tokens": n_doc,
        "fixture16_token_bound": f16.get("token_bound"),
        "rows": rows,
        "truncation": trunc,
        "max_keys": max_keys,
        "summary": summary,
        "comparison": comp,
        "adjudications": [
            {"run": run, "id": qid, **v} for (run, qid), v in ADJ.items()
        ],
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Markdown tables.
    print("## 16K fixture at 500K (10 questions)\n")
    print("| id | cat | passage tok (depth; dist to Q) | expected | c30 quote / verdict | srv30 quote / verdict |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        if "c30" not in r["cells"]:
            continue
        def cell(run):
            c = r["cells"][run]
            mark = "PASS" if c["machine"] else "FAIL"
            if c["adjudicated"] != c["machine"]:
                mark += "->" + ("PASS" if c["adjudicated"] else "FAIL")
            note = f" ({c['category']})" if c["category"] else ""
            return f"{c['quote'][:70]} [{mark}{note}]"
        print(f"| {r['id']} | {r['category']} | {r['token_position']}-{r['token_end']} "
              f"({r['depth']:.2%}; {r['distance_to_query']:,}) | {r['expected']} | "
              f"{cell('c30')} | {cell('srv30')} |")
    print("\n## 500K fixture, 20Q (srv30)\n")
    print("| id | cat | passage tok (depth; dist to Q) | expected | model quote | machine -> adj |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        if "srv30_20q" not in r["cells"]:
            continue
        c = r["cells"]["srv30_20q"]
        mark = "PASS" if c["machine"] else "FAIL"
        if c["adjudicated"] != c["machine"]:
            mark += "->" + ("PASS" if c["adjudicated"] else "FAIL")
        note = f" ({c['category']})" if c["category"] else ""
        print(f"| {r['id']} | {r['category']} | {r['token_position']} "
              f"({r['depth']:.2%}; {r['distance_to_query']:,}) | {r['expected']} | "
              f"{c['quote'][:80]} | {mark}{note} |")
    print("\n## Scores\n")
    for run, s in summary.items():
        print(f"- {run}: machine {s['machine']}/{s['total']}, adjudicated {s['adjudicated']}/{s['total']}")
    print("\n## Same fixture, every stored cell\n")
    print("| cell | score | failed |")
    print("|---|---:|---|")
    for run, c in comp.items():
        print(f"| {run} | {c['passed']}/{c['total']} | {','.join(c['failed'])} |")
    print("\n## Truncation (end_pos == ctx + question + generated)\n")
    bad = [t for t in trunc if not t["fits"]]
    print(f"- {len(trunc)} question footers; {len(bad)} exceed max_keys")
    for run in ("c30", "srv30", "srv30_20q"):
        ts = [t for t in trunc if t["run"] == run]
        print(f"- {run}: max_keys {max_keys[run]}, ctx {ts[0]['ctx']}, "
              f"end_pos range {min(t['end_pos'] for t in ts)}-{max(t['end_pos'] for t in ts)}, "
              f"generated range {min(t['implied_generated'] for t in ts)}-{max(t['implied_generated'] for t in ts)}")
    print(f"\njson -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
