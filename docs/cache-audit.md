# Warm prefix reuse audit

Question: can the server reuse a long common prefix so retrieval queries do not re-prefill
the whole 32K/500K document?

## Observed

A 4K control sent two `/completion` requests with the same 3,176-token prefix and different
short questions, `cache_prompt=true`:

```
q=What is the title of the document? prompt_n=3176 cache_n=0
q=Who is the author?               prompt_n=3173 cache_n=0
```

The second request re-evaluated the full prefix. The 32K retrieval attempt showed the same
behavior: the first query had `prompt_n=32656`, and the next query started a fresh 32K
prefill. The run was stopped because nine queries would have cost nine prefills.

## Source notes

`tools/server/server-context.cpp` computes `n_past` from the slot's cached prompt when
`slot.task->params.cache_prompt` is true, and `tools/server/server-context.cpp` saves/loads
slot prompts through `update_prompt_cache`. The exact-prefix path is independent of
`n_cache_reuse` (KV shifting), which is separately gated by `llama_memory_can_shift`.

The failure was not attributed further. Possible causes include the hybrid attention +
recurrent memory state not surviving `prompt_save`/`prompt_load`, or the slot being cleared
between tasks. A `-lv 4` cache-state trace is needed to separate them; it was not run inside
the cold-run budget.

## Consequence

- No warm retrieval result is claimed.
- The 32K retrieval attempt is partial: one query, no cached repeats.
- Cold performance runs use `cache_prompt=false` and are unaffected.
- A 500K retrieval suite would need a full 500K prefill per query unless this is fixed; that
  is outside the budget.
