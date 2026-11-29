# Chat / instruct for the 500K engine

Status: CPU-side complete and unit-tested. **No generation has been run** — the GPU
was owned by M6's 500K prefill while this was built. Everything below is either
measured on CPU (token ids, encoder fidelity, state machine) or read from the
model's own template. Nothing here is a quality claim.

Model: `models\Inkling-2-Mini-UD-IQ2_XXS.gguf`, `tokenizer.chat_template` (6,868 chars),
`tokenizer.ggml.tokens` (200,058 entries), `tokenizer.ggml.model = gpt2`,
`tokenizer.ggml.pre = inkling2`, `add_bos = false`, `add_eos = false`.
Raw dump: `results/raw/chat500k/token-dump.txt` (produced by
`scripts/chat_tokens_dump.py`, metadata only).

## Control tokens

All seven are `token_type = 3` (CONTROL) and appear exactly once in the vocabulary.
`rust-engine/src/chat.rs` resolves them from `tokenizer.ggml.tokens` and **fails
loudly** on a missing or duplicated entry; `SpecialTokens::expected()` hard-codes the
measured ids and the unit tests assert both directions.

| Token | Id |
|---|---:|
| `<|message_user|>` | 200000 |
| `<|message_model|>` | 200001 |
| `<|message_system|>` | 200002 |
| `<|content_text|>` | 200004 |
| `<|content_model_end_sampling|>` | 200006 (also `tokenizer.ggml.eos_token_id`) |
| `<|content_thinking|>` | 200008 |
| `<|end_message|>` | 200010 |

Vocabulary also has `<|endoftext|>` = 199999 (padding = 199999 per the GGUF),
`<|content_image|>` = 200005, and 60 control tokens in total. `200003/200007/200009/...`
are `<|unused_*|>` fillers.

## Template fields

The template is a plain Jinja string with no `add_generation_prompt` branch. The
turn grammar it emits:

```
user:       <|message_user|><|content_text|>TEXT<|end_message|>
assistant:  <|message_model|><|content_thinking|>REASONING<|end_message|>
            <|message_model|><|content_text|>ANSWER<|end_message|>
            <|content_model_end_sampling|>
system:     <|message_system|><|content_text|>TEXT<|end_message|>
```

Rules that matter for exact reproduction:

1. The role token is repeated for **every content block** of an assistant turn: a
   thinking block starts with `<|message_model|><|content_thinking|>`, the answer
   block repeats `<|message_model|><|content_text|>`.
2. An assistant message with reasoning but empty content emits only the thinking
   block, then `<|content_model_end_sampling|>`.
3. Every assistant message ends with `<|content_model_end_sampling|>`, including
   historical ones. It is the end-of-sampling marker, not just an EOS.
4. The effort message is emitted **once**, immediately before the first non-system
   message; if every message is a system message it is emitted at the end.
5. There is no generation prompt. Our builder appends
   `<|message_model|><|content_thinking|>` after the last user turn so the model
   starts its assistant turn in thinking mode. `ChatConfig::prime_thinking` controls
   this; the budget counts from that point.

Not implemented (the template has branches we do not exercise): `tools` /
`tool_declare`, tool-call rendering (`<|content_invoke_tool_json|>`), the `tool`
role, assistant/tool `name` suffixes, image parts (`<|content_image|>` +
`<|unused_200054|>`), and audio (the template raises). `ChatConfig` covers system /
user / assistant text and assistant reasoning only.

## Reasoning effort

Two forms, identical outcome: a name or a float in `[0.0, 0.99]`.

| Name | Value |
|---|---:|
| none | 0.0 |
| minimal | 0.1 |
| low | 0.2 |
| medium | 0.7 |
| high | 0.9 |
| xhigh | 0.99 |
| max | 0.99 |

Default when unspecified: **0.9**. Rendered as one system message:

```
<|message_system|><|content_text|>Thinking effort level: X<|end_message|>
```

`X` is `0` for zero (the template's special case) and the plain shortest decimal
otherwise (`0.9`, `0.99`, `0.7`). Out-of-range values are rejected by
`ReasoningEffort::parse`, mirroring the template's `raise_exception`.

## Thinking budget

Semantics implemented in `chat::ThinkBudget` / `chat::ChatSession`, and wired into
`prefill-chain --decode` as `--think-budget N`:

- Count tokens **sampled** after the last `<|content_thinking|>` in the prompt. The
  counter is reset at that prompt token, so reasoning in earlier turns never counts.
- When the count reaches `N`, emit the forced triple and switch to answer mode:

  ```
  <|end_message|> <|message_model|> <|content_text|>     ids 200010 200001 200004
  ```

  These are fed to the model as **real inputs** (three extra decode steps), not
  spliced into the output afterwards, so the KV cache stays consistent.
- `N = 0` forces the triple immediately after the prompt's `<|content_thinking|>`,
  before the first sample.
- If the model emits `<|end_message|>` by itself, the budget does not fire again.
- Forced tokens do not count toward the budget and do not count as thinking.
- Generation stops at `<|content_model_end_sampling|>` or `max_tokens`
  (`--decode N` in the chain, `--max-tokens` in `chat-plan`).
- `N` larger than the model's own limit changes nothing: the model closes thinking
  itself.

The author's card caps thinking at **4096 tokens**. `chat-plan --max-tokens` defaults
to 4096 to match; the chain's `--decode` remains the hard step cap.

## Sampling defaults

Author-recommended settings, now the decode defaults:

- `temperature = 0.6` (`chat::DEFAULT_TEMP`)
- `top_p = 1.0` (`chat::DEFAULT_TOP_P`)

**Do not use greedy/argmax for chat.** The model card says temperature 0 makes this
family loop inside its thinking. `graph48` uses the argmax path, so it is not a chat
harness. `--temp 0` is kept as an escape hatch for deterministic debugging and prints:

```
WARNING: --temp 0 (greedy/argmax) is not a supported chat setting for this model
family. The model author's card says greedy decoding loops inside its thinking.
Use --temp 0.6 --top-p 1.0; --temp 0 is an escape hatch for deterministic
debugging only.
```

The chain's existing recent-token dampening (divide positive logits / multiply
negative by 1.1 for the last 64 tokens, `chat::REPEAT_DAMP`) is preserved so chat
decoding differs from previous runs only in temperature and top-p.

## Tokenizer path

`chat::Vocab` reads the GGUF metadata section only (0.18 s) and implements the exact
encoder:

1. Pre-tokenizer = llama.cpp `LLAMA_VOCAB_PRE_TYPE_INKLING` regex (o200k family with
   `\p{M}` added to the letter classes), leftmost match, gaps emitted as fragments.
2. Byte-level BPE in the GPT-2 byte→unicode alphabet, rank = index in
   `tokenizer.ggml.merges`, ties by left index.
3. Whole-fragment vocabulary shortcut (llama.cpp's `ignore_merges` behaviour). This
   is not cosmetic: `" voices"` is token 193067, while rank-greedy BPE alone yields
   `Ġ` + `voic` + `es`.

Measured fidelity: `fixtures/prompt-500k.txt` (1,907,817 chars) encodes to
**499,995 / 499,995 ids identical** to `fixtures/prompt-500k.ids`, in 0.38-0.40 s.
That reference file was produced by `build/b12810-vulkan/llama-tokenize.exe`; the
same binary was used as the oracle for the tricky-string cases in the tests
(`--device none`, tokenizer only, no inference, no GPU work). Seven of those
cases are hard-coded in the unit tests.

Decode path: `chat::detokenize` maps ids back through the byte alphabet and renders
control tokens as their literal `<|...|>` strings. `chat::split_thinking` returns
`(thinking, answer, control_ids)` for logging. `prefill-chain --decode --chat-log`
prints the three streams at the end of a run.

## Usage

Prompt construction (CPU, no GPU):

```
cd rust-engine
cargo run --release --bin chat-plan -- \
  --system "You are a careful assistant." \
  --prompt "Name a color, then explain in one sentence why the sky is blue." \
  --effort high --think-budget 50 --print-text --roundtrip \
  --out-ids ..\results\raw\chat500k\prompt-demo.ids
```

`chat-plan` writes raw little-endian `u32`, the format `prefill-chain --ids` reads.
Then prefill those ids into the 48-slot checkpoint (existing path) and decode:

```
prefill-chain ... --ids ..\results\raw\chat500k\prompt-demo.ids --ctx 68 --visits48
prefill-chain ... --visits48 --decode 512 --think-budget 50 --chat-log --ctx 68 \
  --ids ..\results\raw\chat500k\prompt-demo.ids --ckpt-tag <tag>
```

Self-check and encoder check (both CPU, both pass):

```
cargo run --release --bin chat-plan -- --check
cargo run --release --bin chat-plan -- --encode-file ..\fixtures\prompt-500k.txt \
  --encode-check ..\fixtures\prompt-500k.ids
```

Logs: `results/raw/chat500k/check.txt`, `encode-check.txt`, `cargo-test.log`.

## Wiring status

`rust-engine/src/chat.rs` and `bin/chat-plan.rs` are self-contained and committed.
The ~100-line decode-loop wiring (`--think-budget`, `--chat-log`, temp/top-p
defaults, detok print) is applied to `bin/prefill-chain.rs` in the working tree but
**not committed**: that region of the file is another agent's uncommitted decode
sampling work (`sample_logits`, `HeadGpu::logits`), and committing it would commit
their in-flight changes. The exact hunk is saved as
`patches/chat-500k-decode-wiring.patch` (verified: pre-image blob `2f9d77e`,
post-image blob `a8e3375`, byte-exact against the working file). Apply it after the
decode sampling change lands, or commit the two together.

## Known unknowns

- **Nothing has been generated.** Every quality statement about effort or the budget
  is untested on this model. The budget only guarantees a token-count transition.
- The author cap is 4096 thinking tokens. What a smaller budget does to answer
  quality is unmeasured; what it does to **long-document** answers (500K prompt,
  needle-in-haystack) is unmeasured by anyone, including the author.
- The effort message is an input, not a control loop. Whether the model respects
  `0.0` vs `0.99` on this quant, and how much thinking length actually changes, is
  unmeasured.
- `temp 0` looping is the author's report, not our measurement. We have not confirmed
  it on this GGUF; we only refuse to make argmax the chat default.
- Encoder fidelity is exact on English prose (499,995 ids) and seven tricky strings.
  Untested: long CJK/Indic runs, emoji ZWJ sequences, unusual combining marks. The
  pre-tokenizer's `\p{L}`/`\p{M}` classes are approximated with
  `char::is_alphabetic()` plus a combining-mark range table, which is not a full
  Unicode property table.
- The template's tool/vision/name branches are unimplemented, so multi-turn tool
  conversations cannot be built yet.
- Chat decoding still needs the prompt prefilled through the normal 48-slot path;
  there is no persistent server with cached template prefix. The chat ids themselves
  are new tokens for every conversation (no prefix reuse).
- The forced triple is three full decode steps at ~1 token per step; at 500K context
  that is 3x the per-token cost of the budget event itself. Not measured end to end.
- `--decode N` counts forced steps too, so a run with a tight budget returns fewer
  *content* tokens than `N`.
