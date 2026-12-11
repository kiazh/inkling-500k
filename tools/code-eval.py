"""Code gate: ask for a function, then RUN it against hidden tests.

The 10Q retrieval harness cannot see token-level damage: a pruned model passes retrieval and
still emits `[a-zA0-9.-]` instead of `[a-zA-Z0-9.-]`. This harness catches that class of damage
because a mangled character class fails the tests.

Each task: (id, prompt, tests). `tests` is a list of (call, expected) evaluated with the
generated source in scope. Nothing is written to disk except the answers TSV.

Usage:
    python tools/code-eval.py --tag r208 --n-predict 700
"""
import argparse, json, re, sys, time, urllib.request
from pathlib import Path

HOST = "http://127.0.0.1:8099"

TASKS = [
    ("email",
     "Write a Python function `validate_email(s)` returning bool, using a regex. Code only, no prose.",
     [('validate_email("a.b+c@example.co.uk")', True),
      ('validate_email("nope@@x..y")', False),
      ('validate_email("plain")', False)]),
    ("merge",
     "Write a Python function `merge(a, b)` that merges two sorted lists into one sorted list in O(n). Code only.",
     [("merge([1,4,7],[2,3,9])", [1, 2, 3, 4, 7, 9]),
      ("merge([], [1,2])", [1, 2]),
      ("merge([5], [])", [5])]),
    ("palindrome",
     "Write a Python function `lps(s)` returning the longest palindromic substring of s. Code only.",
     [('lps("babad") in ("bab","aba")', True),
      ('lps("cbbd")', "bb"),
      ('lps("a")', "a")]),
    ("balanced",
     "Write a Python function `is_balanced(s)` that returns True iff brackets ()[]{} are balanced. Code only.",
     [('is_balanced("([]{})")', True),
      ('is_balanced("([)]")', False),
      ('is_balanced("")', True)]),
    ("lru",
     "Write a Python class `LruCache` with `__init__(capacity)`, `get(key)`, `put(key, value)`, O(1) and a threading lock. Code only.",
     [("c=LruCache(2); c.put(1,1); c.put(2,2); c.get(1); c.put(3,3); (c.get(2), c.get(3))", (None, 3))]),
    ("bsearch",
     "Write a Python function `bsearch(arr, x)` returning the index of x in a sorted list, or -1. Code only.",
     [("bsearch([1,3,5,7],5)", 2), ("bsearch([1,3,5,7],2)", -1), ("bsearch([],1)", -1)]),
    ("flatten",
     "Write a Python function `flatten(nested)` that flattens arbitrarily nested lists into one list. Code only.",
     [("flatten([1,[2,[3,[4]]]])", [1, 2, 3, 4]),
      ("flatten([])", []),
      ("flatten([[],[1]])", [1])]),
    ("roman",
     "Write a Python function `to_roman(n)` converting 1..3999 to a Roman numeral string. Code only.",
     [("to_roman(1994)", "MCMXCIV"), ("to_roman(4)", "IV"), ("to_roman(3999)", "MMMCMXCIX")]),
]


def post(path, payload, timeout=900):
    req = urllib.request.Request(HOST + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def extract(text):
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def run_task(src, tests):
    ns = {}
    try:
        exec(compile(src, "<gen>", "exec"), ns)
    except Exception as e:
        return False, f"compile/exec error: {type(e).__name__}: {e}"
    for call, want in tests:
        try:
            # a test call may be a statement sequence (e.g. the LRU task):
            # exec all but the last statement, eval the last expression
            parts = [p.strip() for p in call.split(";") if p.strip()]
            if len(parts) == 1:
                got = eval(call, ns)
            else:
                for stmt in parts[:-1]:
                    exec(compile(stmt, "<test>", "exec"), ns)
                got = eval(parts[-1], ns)
        except Exception as e:
            return False, f"{call} raised {type(e).__name__}: {e}"
        if got != want:
            return False, f"{call} -> {got!r}, want {want!r}"
    return True, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ids", default="", help="comma-separated task ids (default: all)")
    ap.add_argument("--n-predict", type=int, default=700)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--thinking", default="off")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = Path(args.out or f"results/raw/qwen/code-{args.tag}.tsv")
    out.parent.mkdir(parents=True, exist_ok=True)
    want = {s.strip() for s in args.ids.split(",") if s.strip()}
    tasks = [t for t in TASKS if not want or t[0] in want]
    rows, passed = [], 0
    for tid, prompt, tests in tasks:
        t0 = time.time()
        try:
            r = post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": prompt}],
                "n_predict": args.n_predict, "temperature": args.temp,
                "chat_template_kwargs": {"enable_thinking": False,
                                         "reasoning_effort": args.thinking}})
        except Exception as e:
            rows.append((tid, "ERR", str(e)[:80], 0.0, 0))
            print(f"[{tid}] request failed: {e}")
            continue
        text = r["choices"][0]["message"]["content"] or ""
        tps = r["timings"].get("predicted_per_second", 0.0)
        ok, why = run_task(extract(text), tests)
        passed += ok
        rows.append((tid, "PASS" if ok else "FAIL", why.replace("\t", " "), tps, r["timings"]["predicted_n"]))
        print(f"[{tid:10s}] {'PASS' if ok else 'FAIL'}  {tps:5.1f} tok/s  {time.time()-t0:5.1f}s  {why[:70]}")

    print(f"\n{args.tag}: {passed}/{len(tasks)} code tasks pass")
    with open(out, "w", encoding="utf-8") as f:
        f.write("task\tresult\tdetail\ttok_s\ttokens\n")
        for row in rows:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"wrote {out}")
    return 0 if passed == len(TASKS) else 1


if __name__ == "__main__":
    sys.exit(main())

