"""Validate the exact encoder rule (INKLING regex + whole-fragment lookup + BPE)
against the b12810 llama-tokenize oracle on tricky strings. CPU only, --device none.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import regex
from bpe_proto import load_vocab, Encoder, to_symbols, ROOT

REGEX_INKLING = (
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
rx = regex.compile(REGEX_INKLING)
tokens, merges = load_vocab()
vocab = {t: i for i, t in enumerate(tokens)}
enc = Encoder(tokens, merges)


def fragments(text):
    """Leftmost match, gaps emitted as their own fragments (llama.cpp split semantics)."""
    out = []
    pos = 0
    for m in rx.finditer(text):
        if m.start() > pos:
            out.append(text[pos:m.start()])
        if m.end() > m.start():
            out.append(m.group(0))
        pos = m.end()
    if pos < len(text):
        out.append(text[pos:])
    return out


def encode(text):
    out = []
    for w in fragments(text):
        sym = "".join(to_symbols(w))
        if sym in vocab:
            out.append(vocab[sym])
        else:
            for s in enc.bpe(w):
                out.append(vocab[s])
    return out


EXE = ROOT / "build" / "b12810-vulkan" / "llama-tokenize.exe"
MODEL = ROOT / "models" / "Inkling-2-Mini-UD-IQ2_XXS.gguf"


def oracle(text):
    r = subprocess.run([str(EXE), "--device", "none", "-m", str(MODEL), "-p", text, "--ids"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = [l for l in r.stdout.splitlines() if l.strip().startswith("[")]
    return eval(line[-1]) if line else None


CASES = [
    "Hello world", "HELLO", "HelloWorld", "abc123def", "1234567", "!!!???", "a\n\nb",
    "don't", "日本語", "🙂", "  \n  ", "e.g.", "The Project Gutenberg eBook",
    "voices", " voices", "the the the", "40,000", "CHAPTER I", "It's 3.14, right?",
    "    indented code", "x=1;y=2", "\t\ttabbed", "END\n\n", "a  b", "Ça va?", "naïve",
]

ok = bad = 0
for c in CASES:
    want = oracle(c)
    got = encode(c)
    status = "OK " if want == got else "DIFF"
    if want == got:
        ok += 1
    else:
        bad += 1
        print(f"{status} {c!r}\n   want {want}\n   got  {got}")
print(f"\n{ok} matched, {bad} differed of {len(CASES)}")
