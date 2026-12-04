import sys
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\build\llama-b12810-xkv\gguf-py")
import gguf
import numpy as np

for path, names in [
    (r"C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf", ["output.weight"]),
    (r"C:\Users\kiash\inkling-500k\models\atomic\dspark-Inkling-2-Mini-Q4_K_M.gguf",
     ["markov_w2.weight", "markov_w2.bias", "markov_w1.weight"]),
]:
    r = gguf.GGUFReader(path)
    print("==", path)
    print("kv", len(r.fields), "tensors", len(r.tensors))
    for t in r.tensors:
        if t.name in names:
            print(t.name, t.tensor_type.name, "shape", list(t.shape), "nbytes", t.data.nbytes,
                  "dtype", t.data.dtype, "data.shape", t.data.shape)
    for k in ("general.architecture", "tokenizer.ggml.tokens"):
        f = r.fields.get(k)
        if f is not None:
            print(k, "len", len(f.data) if hasattr(f, "data") else "?")
