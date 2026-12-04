import sys
sys.path.insert(0, r"scripts")
import head_dense_census as c
for m in [r"models\Inkling-2-Mini-UD-IQ2_XXS.gguf", r"models\inkling-ptqF16.gguf"]:
    meta, ts = c.parse(m)
    T = {n:(d,t) for (n,d,t,o) in ts}
    names = [n for n in T if "loop_" in n and n.endswith("ctrl_down.weight")]
    print(m)
    print("  control types:", sorted({c.TYPE_NAME[T[n][1]] for n in names}), "count", len(names))
    tot = sum(c.tbytes(*T[n]) for n in T if "loop_" in n)
    print("  all loop tensors bytes", tot, round(tot/1e6,2), "MB")
    print("  output", c.TYPE_NAME[T["output.weight"][1]])
