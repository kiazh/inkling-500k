"""Check how much of the doc-regime Sigma_q generalises across document tokens.

The 4.13% doc-query result was fitted on the dump that also contains the audit
token. This prints the trace-normalised HS overlap between Sigma_q(all 128) and
Sigma_q(127, token 0 held out), and the whitening mismatch for token 0 under
both fits. Pure stdlib + numpy.
"""
import importlib.util

spec = importlib.util.spec_from_file_location("smf", "scripts/sel-mixture-fit.py")
smf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smf)

doc = smf.load("results/raw/sel-fit/qdump-128k-l5.bin")
Sall, nall = smf.sigma(doc, 5, set())
Shold, nhold = smf.sigma(doc, 5, {0})
q = smf.held_out_queries(doc, 5, [0])[0]
print("rows all/hold", nall, nhold)
for kv in range(8):
    print(f"kv{kv} HS(all,hold)={smf.hs_overlap(Sall[kv], Shold[kv]):.4f} "
          f"proxy_all={smf.mismatch(Sall[kv], q[kv]).mean():.2f} "
          f"proxy_hold={smf.mismatch(Shold[kv], q[kv]).mean():.2f}")
