
## 2026-12-03 22:40 - QA harness audit: 6/10 and 4/20 survive as counts, not as answers; no truncation; the 16K 10/10 is a gone binary [M]

- Fixtures: both `qa-gt16k.json` and `qa-groundtruth-500k.json` verify verbatim
  against `prompt-500k.txt` (30/30; the 16K one also token-exact with
  `llama-tokenize`). Every expected answer is in the 500K document -> (a)=0.
- Truncation: `max_keys = ctx + longest q + decode + 32` (500,386 k-set /
  500,390 20Q); 0/70 end_pos exceed it; `ckpt_guard` reads 499,995 valid keys
  for c30 and srv30 (500,507 rows, +512 pad). The context is the document ->
  (d)=0. srv31/srv128 chunk images remain the only truncation, already void.
- Machine scores reproduce: c30 6/10, srv30 6/10, srv30 20Q 4/20. Hand
  adjudication (quote-verified, `scripts/qa_audit_500k.py`): 6/10, 5/10, 4/20.
  The 6/6 tie is three scoring errors cancelling: c30 k02 false fail
  ("HipHippoly" = Hippolyte) + c30 k08 false pass ("Lise" only in a list);
  srv30 k03 false pass ("Anatole Kuragin's house near Moscow"). The 20Q swaps
  n01 (false pass: asserts NesNetsvitski, the none_of distractor, while a later
  "Rostov" supplies the all_of hit) for r01 (false fail: "VerVera was the
  elder").
- Loss split over 24 machine loss-events: 0 (a), 2 (b: k02, r01), 22 (c), 0 (d).
  The 2 (b) losses meet the audit gate; corrected 6/10, 5/10, 4/20. The
  blanket stutter-fold scorer was tested and rejected: c30 7/10 because it
  turns k01 into a false pass, and it does not fix k02.
- 16K comparison: same absolute passage tokens (2,971-15,433) but distance to
  the query 951-13,356 at 16K vs 484,562-496,967 at 500K; the k-set is a
  primacy-zone test (all <3.1% depth). Same q16d3/seed: 10/10 on the 13:17 K9
  binary, 6/10 on v2fix/main/K9-16:52, 8/10 with --effort high; q16d5 7/6/7
  across seeds. The 16K gate is 6-8/10, not 10/10, and no 500K cell has a
  binary hash.
- "Flat softmax / q4 does not grow": geometry is [M] (top-1 3.5%, top-10
  10.4%, 42% top-1 flips); the 5.34% is [P] (sigma 0.2723 imported from 16K,
  not measured at 500K). QA is 1 seed/temp 0.6/320 tokens and cannot resolve
  the 1-point differences it is being used for.
- Raw: docs/qa-500k-audit.md, results/raw/quality-500k/qa-audit.json,
  c30-500k.md, srv30-500k-16kfixture.md, results/raw/qa-500k/...srv30...txt;
  scripts/qa_audit_500k.py, scripts/qa_stutter_experiment.py. CPU/read only.
- Next: stamp the exe hash/build/effort in every transcript; one binary,
  3 seeds x 30Q; 60Q position-stratified; f32 layer-23 500K reference for
  sigma_q4; assertion-aware scorer.
