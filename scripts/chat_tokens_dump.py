"""Dump the chat template and resolve its special tokens to vocab IDs (CPU only).

Reads only the GGUF metadata section (no tensors, no GPU).
Writes results/raw/chat500k/token-dump.txt so the IDs are a committed artifact.
"""
import json
import struct
import sys
from pathlib import Path

MODEL = Path(sys.argv[1] if len(sys.argv) > 1 else
             r"C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else
           r"C:\Users\kiash\inkling-500k\results\raw\chat500k\token-dump.txt")

SPECIALS = [
    "<|message_user|>",
    "<|message_system|>",
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
]


def rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def rd_val(f, t):
    if t == 8:
        return rd_str(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == 8:
            return [rd_str(f) for _ in range(n)]
        return [rd_val(f, et) for _ in range(n)]
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def main():
    f = open(MODEL, "rb")
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]

    want = {
        "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type", "tokenizer.ggml.merges", "tokenizer.ggml.scores",
        "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token", "tokenizer.chat_template",
        "tokenizer.chat_templates", "general.name",
    }
    meta = {}
    for _ in range(n_kv):
        k = rd_str(f)
        t = struct.unpack("<I", f.read(4))[0]
        if k in want:
            meta[k] = rd_val(f, t)
        else:
            # skip cheaply
            if t == 8:
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, 1)
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                if et == 8:
                    for _ in range(n):
                        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                else:
                    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                          10: 8, 11: 8, 12: 8}[et]
                    f.seek(sz * n, 1)
            else:
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                      10: 8, 11: 8, 12: 8}[t]
                f.seek(sz, 1)

    tokens = meta["tokenizer.ggml.tokens"]
    types = meta.get("tokenizer.ggml.token_type")
    lines = []
    p = lines.append
    p(f"model={MODEL}")
    p(f"gguf_version={ver} tensors={n_tensors} kv={n_kv} vocab={len(tokens)}")
    for k in ("tokenizer.ggml.model", "tokenizer.ggml.pre", "general.name"):
        if k in meta:
            p(f"{k}={meta[k]}")
    for k in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
              "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token",
              "tokenizer.ggml.add_eos_token"):
        if k in meta:
            p(f"{k}={meta[k]}")
    p("")
    p("-- special token ids --")
    ids = {}
    for s in SPECIALS:
        hits = [i for i, tok in enumerate(tokens) if tok == s]
        ids[s] = hits
        p(f"{s}\tcount={len(hits)}\tids={hits}")
        if len(hits) == 1 and types is not None:
            p(f"    token_type={types[hits[0]]}")
    dup = [t for t in SPECIALS if len([i for i, tok in enumerate(tokens) if tok == t]) != 1]
    p("")
    p(f"all_unique={not dup}")
    if dup:
        p(f"NOT UNIQUE: {dup}")

    ct = meta.get("tokenizer.chat_template")
    p("")
    p(f"-- tokenizer.chat_template (chars={len(ct) if ct else 0}) --")
    p(ct or "<missing>")

    if "tokenizer.chat_templates" in meta:
        p("")
        p("-- tokenizer.chat_templates keys --")
        p(str(list(meta["tokenizer.chat_templates"].keys())) if isinstance(
            meta["tokenizer.chat_templates"], dict) else "array")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\nwrote {OUT}")

    # machine-readable ids for the doc / tests
    json_out = OUT.with_suffix(".json")
    json_out.write_text(json.dumps({k: v for k, v in ids.items()}, indent=2), encoding="utf-8")
    print(f"wrote {json_out}")


if __name__ == "__main__":
    main()
