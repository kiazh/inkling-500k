"""Measure what reasoning effort actually buys: exact answers, wall time, tokens.

Problem sets like "how many Q's in this passage" cannot separate reasoning from recall, and
Project Euler answers are memorised. So every problem here is computed locally at import time
by `solve`, which means the expected answer is correct by construction and cannot be guessed
from training data.

A response counts only if its final integer matches. The last integer in the answer is used,
because reasoning models restate intermediates and the answer comes last.

Usage:
    python tools/reason-eval.py --levels off,low,high,xhigh --n-predict 2048
"""
import argparse, json, re, sys, time, urllib.request
from pathlib import Path

HOST = "http://127.0.0.1:8099"

PROBLEMS = [
    ("digits-7^777",
     "Compute 7^777. What is the sum of the decimal digits of the result? "
     "Give the final integer on its own line as: ANSWER: <number>",
     lambda: sum(int(d) for d in str(7 ** 777))),
    ("product",
     "Compute exactly 123456789 * 987654321. "
     "Give the final integer on its own line as: ANSWER: <number>",
     lambda: 123456789 * 987654321),
    ("divisors",
     "How many positive divisors does 2^10 * 3^5 * 5^3 have? "
     "Give the final integer on its own line as: ANSWER: <number>",
     lambda: (10 + 1) * (5 + 1) * (3 + 1)),
    ("crt",
     "Find the smallest positive integer n with n mod 7 = 3, n mod 11 = 5, n mod 13 = 7. "
     "Give the final integer on its own line as: ANSWER: <number>",
     lambda: next(n for n in range(1, 7 * 11 * 13 + 1)
                  if n % 7 == 3 and n % 11 == 5 and n % 13 == 7)),
    ("div7-not11",
     "What is the sum of all integers n with 1 <= n <= 1000000 such that 7 divides n and 11 "
     "does not divide n? Give the final integer on its own line as: ANSWER: <number>",
     lambda: sum(n for n in range(7, 1000001, 7) if n % 11 != 0)),
    ("trailing-500!",
     "How many trailing zeros does 500! have? "
     "Give the final integer on its own line as: ANSWER: <number>",
     lambda: sum(500 // 5 ** k for k in range(1, 5))),
]


def post(path, payload, timeout=3600):
    req = urllib.request.Request(HOST + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def last_int(text):
    found = re.findall(r"-?\d[\d,]*", text.replace(",", ""))
    return int(found[-1]) if found else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="off,low,high,xhigh")
    ap.add_argument("--ids", default="", help="comma-separated problem ids (default: all)")
    ap.add_argument("--n-predict", type=int, default=2048)
    ap.add_argument("--out", default="results/raw/qwen/reason-effort.json")
    args = ap.parse_args()

    levels = [s.strip() for s in args.levels.split(",") if s.strip()]
    want = {s.strip() for s in args.ids.split(",") if s.strip()}
    probs = [p for p in PROBLEMS if not want or p[0] in want]
    expected = {pid: solve() for pid, _, solve in probs}
    results = {}

    for lvl in levels:
        rows, passed, total_s, total_tok = [], 0, 0.0, 0
        for pid, prompt, _ in probs:
            t0 = time.time()
            try:
                r = post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": prompt}],
                    "n_predict": args.n_predict, "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": lvl != "off",
                                             "reasoning_effort": lvl}})
            except Exception as e:
                rows.append({"id": pid, "ok": False, "error": str(e)[:120]})
                print(f"  [{lvl}/{pid}] request failed: {e}")
                continue
            dt = time.time() - t0
            msg = r["choices"][0]["message"]
            text = (msg.get("content") or "")
            think = (msg.get("reasoning_content") or "")
            fin = r["choices"][0].get("finish_reason")
            tok = r["timings"]["predicted_n"]
            got = last_int(text)
            ok = got == expected[pid]
            passed += ok
            total_s += dt
            total_tok += tok
            rows.append({"id": pid, "ok": ok, "got": got, "want": expected[pid],
                         "finish": fin, "tokens": tok, "think_chars": len(think),
                         "sec": round(dt, 1)})
            print(f"  [{lvl}/{pid:14s}] {'PASS' if ok else 'FAIL'} {dt:6.1f}s "
                  f"{tok:5d} tok think={len(think):5d}ch got={got} want={expected[pid]}")
        results[lvl] = {"passed": passed, "total": len(probs),
                        "sec": round(total_s, 1), "tokens": total_tok,
                        "rows": rows}
        print(f"{lvl}: {passed}/{len(PROBLEMS)}  {total_s:.0f}s  {total_tok} tok\n")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"{'level':8} {'pass':>6} {'sec':>7} {'tok':>7}  s/problem")
    for lvl, r in results.items():
        print(f"{lvl:8} {r['passed']}/{r['total']:<4} {r['sec']:7.0f} {r['tokens']:7d}  "
              f"{r['sec']/r['total']:6.1f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

