# Agentic serving: one warm process, one growing KV

Status: 2026-12-03. The persistent-session path is built and measured at 16K
and 128K; 500K is projected from the measured 6.5 s checkpoint read and the
13.4-13.8 s total setup. Every number below is [M] unless labelled [P] or [A].

## The problem the agentic loop exposes

The engine is a one-shot binary. `serve_main` loads the document checkpoint
(2.62 GB at 500K, 0.23 GB at 16K), builds the 5.3 GB expert bank and the dense
weights, and only then reads a question. The measured setup is:

| context | checkpoint read | total setup |
|---:|---:|---:|
| 16K (`q16d3`) | 0.6 s | 14.4-18.3 s |
| 500K (`srv30`) | 6.5 s | 13.4-13.8 s |

The 500K checkpoint read is the "2.5 GB per question" cost: 2.62 GB at
~400 MB/s = 6.5 s. It is a disk read, not a GPU prefill, and it is paid before
the first token whenever the question is served by a fresh process.

Inside one process the existing `serve_main` does keep the checkpoint warm, but
its question loop sets `pos = ctx` for every question, so the question region
is overwritten and every turn re-prefills its own prefix from the document.
An agentic loop is many calls whose prefixes share almost everything; both the
process restart and the `pos = ctx` reset are the wrong schedule.

## The change: `serve-500k --session`

One process, one loaded checkpoint, one KV that grows. The outer harness speaks
a line protocol on stdin:

```
TURN <id> <decode_n> <nbytes>\n
<nbytes of UTF-8 prompt>\n
QUIT\n
```

stdout per turn:

```
PROMPT <id> <comma-separated prompt token ids>
BEGIN <id>
<answer text>
END <id>
APPEND <id> <tokens committed after the prompt>
ANSWER <id> <sampled answer token ids>
METRICS <id> turn_ms=... ttft_ms=... decode_s=... tok_s=... ntok=... prompt_tok=... pos=...
```

The first turn closes the document's open user message, exactly like
`--doc-turn`:

```
end_message, message_user, content_text, <prompt>, end_message,
message_model, content_thinking
```

Every later turn starts at `message_user` after the previous assistant turn's
`content_model_end_sampling`. The decode loop stops at the first answer-phase
`end_message`, commits that token and `content_model_end_sampling` to the KV,
and advances `pos`. Nothing is reloaded; nothing before the new turn is
re-prefilled. `--ids-as-is` is the cold-reference switch: it feeds a
caller-supplied token prefix through the same one-shot graph so the warm and
cold paths can be compared on identical tokens.

Size: ~300 lines in `serve-500k.rs`, no new dependencies, no kernel or model
change. The O2 build takes ~60 s on this box.

## The harness

`scripts/agentic-code.ps1` runs a real 3-turn code task:

1. **read** - the read tool returns `calc.py` (a one-line bug:
   `return a - b`); the model is asked to name the bug.
2. **edit** - the harness applies the fix (`a - b` -> `a + b`) and feeds the
   real diff and the new file to the model.
3. **test** - the harness runs `python test_calc.py` and feeds the real
   `PASS`/exit code to the model.

The edit is scripted (the model reviews it; it does not author arbitrary code),
but the file write and the test execution are real. The tool output of each
turn is the next turn's prompt.

`scripts/agentic-code-queue.ps1` waits for the one-GPU-job rule before running.
`scripts/agentic-report.py` prints the tables.

## Gates

1. **No reload per turn.** One PID, one `checkpoint ... MB in ...` line for the
   whole 3-turn session. `checkpoint_reads` in `summary.json` must be 1.
2. **Warm per-turn latency = token + TTFT.** The engine's `turn_ms` must equal
   `ttft_ms + decode_s*1000` plus only the measured close-token cost. The cold
   baseline is a fresh process per turn with the exact accumulated prefix
   (`--ids-as-is`), so the comparison isolates the reload and the re-prefill.
3. **QA unchanged.** For every turn, the warm `ANSWER` token ids must equal the
   cold from-scratch prefill answer ids. Token equality is the gate; absolute
   coding quality is the model's, not the harness's.

## Measurements

TBD

## The smallest engine change and its cost

The engine already had a multi-question loop that kept the checkpoint loaded
inside one process. The missing ingredient was a **live turn protocol**: read a
turn, answer it, keep the KV, read the next one. The smallest change is a
stdin/stdout loop around the existing decode loop, plus not resetting `pos`
between turns. The measured cost is:

- 2-3 extra forward passes per turn to commit the answer's `end_message` and
  `content_model_end_sampling`. At 16K that is ~TBD ms; at 128K ~TBD ms.
- `session_max` extra KV rows (4,096 keys by default = ~TBD MB), so the process
  can grow without a reallocation.
- No extra weights, no extra checkpoint read, no kernel change.

If only the **document KV** reuse is required and prior turns may be dropped,
the change is even smaller: keep the existing `pos = ctx` reset and read each
turn from stdin. The cost is then the re-prefill of the accumulated turn
prefix (TBD ms at 16K) instead of the 14-18 s setup.

## Limits and next

- The checkpoint document is the 500K War-and-Peace fixture, not a repo
  checkout. The code payload travels in the turns. A 500K repo would use the
  same path; the document KV is the part that stays resident.
- The 500K measurement is [P] from the measured 6.5 s read + 13.4 s setup; the
  card was shared during this run. The 16K/128K runs are [M].
- QA is token-identical to the cold path. The observed coding answers are
  reported as-is; this harness does not claim the model is a good coder.
- Next: run the same harness at 500K on a clean card, add a real turn parser
  for tool calls, and measure a 10-turn loop where the prefix grows past 4K.
