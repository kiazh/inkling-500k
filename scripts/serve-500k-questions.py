"""Build fixtures/serve-500k-questions.tsv: id<TAB>text<TAB>comma-ids.

The engine is token-id native; this uses the same llama-tokenize binary as
scripts/quality-500k.py.  Prompt template (appended to the 499,995-token
document checkpoint): "\\n\\nQuestion: <q>\\nAnswer:".
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "Inkling-2-Mini-UD-IQ2_XXS.gguf")
TOKENIZER = os.path.join(ROOT, "build", "llama-b12810-xkv", "build-vulkan", "bin", "llama-tokenize.exe")
OUT = os.path.join(ROOT, "fixtures", "serve-500k-questions.tsv")

QUESTIONS = [
    ("q_author", "Who wrote War and Peace?"),
    ("q_natasha", "Which character marries Natasha Rostova at the end of the novel?"),
    ("q_summary", "Summarize the central events of the novel."),
]


def encode(text):
    import tempfile
    fd, p = tempfile.mkstemp(prefix="s500k-", suffix=".txt")
    os.close(fd)
    try:
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        cmd = [TOKENIZER, "-m", MODEL, "-f", p, "--ids", "--no-bos", "--log-disable"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if r.returncode != 0:
            r = subprocess.run(cmd[:-1], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if r.returncode != 0:
            raise SystemExit(r.stderr[-2000:])
        out = r.stdout
        if "[" in out and "]" in out:
            out = out[out.find("["): out.rfind("]") + 1]
        return [int(x) for x in out.replace("[", " ").replace("]", " ").replace(",", " ").split()]
    finally:
        try:
            os.unlink(p)
        except OSError:
            pass


def main():
    lines = ["# id\ttext\tcomma-separated token ids (prompt includes the Q/A wrapper)"]
    for qid, text in QUESTIONS:
        ids = encode("\n\nQuestion: " + text + "\nAnswer:")
        print(f"{qid}: {len(ids)} tokens: {ids}")
        lines.append(f"{qid}\t{text}\t{','.join(map(str, ids))}")
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
