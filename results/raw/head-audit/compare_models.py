import sys
sys.path.insert(0, r"scripts")
import head_dense_census as c
ma, ta = c.parse(r"models\Inkling-2-Mini-UD-IQ2_XXS.gguf")
mb, tb = c.parse(r"models\inkling-ptqF16.gguf")
A = {n:(tuple(d),t) for (n,d,t,o) in ta}
B = {n:(tuple(d),t) for (n,d,t,o) in tb}
assert set(A)==set(B), (set(A)^set(B))
diff = [(n,A[n],B[n]) for n in A if A[n]!=B[n]]
print("tensor table differences:", len(diff))
from collections import Counter
print(Counter((c.TYPE_NAME[a[1]], c.TYPE_NAME[b[1]]) for _,a,b in diff))
print("non-loop differences:", [n for n,a,b in diff if "loop_" not in n][:10])
loopdiff = [n for n,a,b in diff if "loop_" in n]
print("loop diffs:", len(loopdiff))
# byte delta
sa = sum(c.tbytes(*A[n]) for n in A); sb = sum(c.tbytes(*B[n]) for n in B)
print("payload bytes base", sa, "f16", sb, "delta", sb-sa)
