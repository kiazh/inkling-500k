# Sparse prefill: why this branch was not implemented

The exact path does not meet the operator budget for 500K: measured 32K q4 prefill is
25.1 tok/s, the exploratory fit projects 30.2 h for 500K, and the 500K allocation carries a
3.2 GiB compute arena with 62 scheduler splits. A sparse prefill could reduce global
attention work, but it is a separately scoped implementation, not a patch.

Minimum work for a legitimate test:

1. Dump Q/K blocks from all eight global visits for a small token range; keep held-out
   traces and do not dump full attention matrices.
2. Build an offline dense reference with causal mask, relative bias, sink, log-scale and
   GQA; validate against the runtime on small tensors.
3. Screen XAttention antidiagonal scoring and a simple RBS-style block summary against a
   uniform/local baseline at equal selected-block budgets, including selector cost.
4. Define gates before tuning: held-out retrieval vs dense, logit drift where measurable,
   selector overhead, end-to-end wall time; keep a dense fallback.
5. Implement one winner as opt-in global-prefill only, test all-block equivalence, partial
   tiles, chunk boundaries, grouped heads and sink-once, then run dense vs sparse at 32K
   and feasible 64K/128K.

This pass did not do steps 1-5. No sparse throughput, quality or memory number is claimed.
The branch remains closed until there is an approved long-run budget and a separate plan
that names the implementation, gates and rollback.
