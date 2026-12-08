# Chunked prefill on llama-server: what actually happened, and the working sequence

Build: `C:\Users\kiash\inkling-500k\build\llama-qwen4`, commit `7a7142b20`, build 12991,
Windows, Vulkan, RX 6700 10 GB, i7-8700, 16 GB RAM.

Model under test: `models\qwen4\iq1s\Qwen4-35B-A3B-UD-IQ1_S-*.gguf` (19.8 GB on disk,
`qwen4exp`, 41 blocks, 30 recurrent/delta-net + 10 full-attention layers, 256 experts,
8 active, KV heads 2, head dim 256, QSA indexer).

Status: source + log diagnosis. **No new GPU run was made** - a `llama-cli` (PID 2372,
3.8 GB working set) was already using the device, and the project rule is one GPU job at a
time. Everything below is either read from this tree's source, read from an existing raw
artifact, or explicitly marked as a hypothesis.

The short version: **prefix reuse was not the problem. It worked.** The 492 s is the cost of
the first chunk, which reused nothing, and it cannot be explained by shader compilation
either. The recipe at the end is correct regardless; the throughput number needs a clean
re-measurement before any conclusion is drawn about chunking.

---

## 0. TL;DR

1. **Prefix reuse did happen on chunk 2.** The server log says
   `selected slot by LCP similarity, f_sim_best = 0.500, f_keep = 1.000` and the first
   progress print is `progress = 0.62`, i.e. `(4098 + 1024) / 8197 = 0.6248`. Chunk 2 carried
   4099 new tokens and reused all 4098 cached ones. The premise "chunking made it 10x slower
   instead of incremental" is wrong: chunking *was* incremental.
2. **The 492 s belongs to chunk 1, which by definition has no cache to reuse.** It is not
   shader compilation: the first 1024 tokens of chunk 1 report 8.10 s (126 tok/s), the fastest
   part of the run, and the 4-token tail where the queue drains reports 59 s. That bounds the
   compilation/drain budget at roughly 67 s, <= 14 % of the request. (Caveat: the per-batch
   `t` values are CPU-side and the Vulkan path queues asynchronously, so the shape of the
   breakdown is indicative; the 492 s total is exact because sampling synchronizes.)
3. **The same flags measured 116.7 tok/s for a 32K prefill on this box earlier the same day**
   (`results/raw/qwen/long-pp32k.txt`, 32768 tokens in 280.7 s, `-ub 256 -b 1024 -ctk q4_0
   -ctv q4_0 -ngl 99 -ot per_layer_token_embd=CPU`). The chunked run happened 2 minutes after
   a 32K wedge test was killed, and its first server start failed to become healthy. Treat
   492 s as a *machine-state* number, not a property of the chunking scheme.
4. **`--cache-reuse` is 0 by default and is irrelevant here.** It only shifts KV chunks for
   non-contiguous reuse. A growing prompt is a strict prefix extension, which
   `cache_prompt: true` (already the default) handles. The per-request key, if you ever need
   it, is `n_cache_reuse`.
5. **Use `n_predict: 0`.** The schema documents it: "When 0, no tokens will be generated but
   the prompt is evaluated into the cache". It is also the safest choice on this model: the
   recurrent state has `n_rs_seq = 0`, so **a single decoded token cannot be rolled back**,
   and generating 2+ tokens in a build request silently costs you the whole cache.

---

## 1. What the log actually says (measured)

`results/raw/qwen/chunked-32k.log`:

```
19:20:14 loaded, ctx=262144 chunk=4096 x 8
19:28:26 chunk 1/8: prompt_n=4098 492s 8.3 tok/s  cumulative=4098
19:38:26 chunk 2/8: FAILED after 600s - HttpClient.Timeout of 600 seconds elapsing.
```

`results/raw/qwen/chunked-32k-server.log.err`, the relevant lines:

```
40  0.10.213.569 I slot       select: id  0 | task -1 | selected slot by LRU, n_tokens = 0, t_last = -1
41  0.10.213.600 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0
42  0.18.316.869 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   1024, progress = 0.25, t =   8.10 s / 126.38 t/s
43  1.41.817.942 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   2048, progress = 0.50, t =  91.60 s /  22.36 t/s
44  4.03.638.978 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   3072, progress = 0.75, t = 233.43 s /  13.16 t/s
45  6.28.018.398 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   3838, progress = 0.94, t = 377.80 s /  10.16 t/s
46  7.23.391.173 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   4094, progress = 1.00, t = 433.18 s /   9.45 t/s
47  8.22.478.445 I slot print_timing: id  0 | task 0 | prompt eval time = 492263.83 ms / 4098 tokens (120.12 ms/token, 8.32 t/s)
50  8.22.478.454 I slot print_timing: id  0 | task 0 |    graphs reused =          0
52  8.22.478.761 I slot      release: id  0 | task 0 | stop processing: n_tokens = 4098, truncated = 0
53  8.22.501.227 I slot       select: id  0 | task -1 | selected slot by LCP similarity, f_sim_best = 0.500 (> 0.100 thold), f_keep = 1.000
54  8.22.501.456 I slot launch_slot_: id  0 | task 7 | processing task, is_child = 0
55 11.41.630.613 I slot print_timing: id  0 | task 7 | prompt processing, n_tokens =   1024, progress = 0.62, t = 199.13 s / 5.14 t/s
56 16.57.492.754 I slot print_timing: id  0 | task 7 | prompt processing, n_tokens =   2048, progress = 0.75, t = 514.99 s / 3.98 t/s
57 18.22.786.555 W srv          stop: cancel task, id_task = 7
58 23.10.870.490 I slot      release: id  0 | task 7 | stop processing: n_tokens = 7166, truncated = 0
```

### 1.1 Reading the reuse numbers

`progress` is `slot.prompt.n_tokens() / task->n_tokens()` (`server-context.cpp:770-782`),
and `slot.prompt.n_tokens()` is `n_past + newly decoded tokens` for the batch being printed.

- Chunk 1: 4098 tokens, so `1024/4098 = 0.25`, `2048/4098 = 0.50`, ... exactly the log.
- Chunk 2: 8197 tokens. First print `(4098 + 1024) / 8197 = 0.6248`, printed as `0.62`. If
  reuse had not happened, the first print would have been `1024/8197 = 0.125`.
- `f_sim_best = 0.500` is `4098/8197 = 0.50006`. `f_keep = 1.000` says the *entire* cached
  slot prompt (4098 tokens) is a prefix of the new prompt.
- `n_tokens = 4098` at release on line 52 confirms the slot prompt is exactly the chunk, with
  no generated token evaluated into the KV.

So chunk 2 was a true incremental prefill: 4098 reused, 4099 new. It was just slow
(4-5 tok/s), and the HTTP client gave up at 600 s.

### 1.2 The per-batch cost is the whole story

Deltas from the cumulative `t` values, chunk 1:

| batch | tokens | this batch (s) | ms/token | cumulative depth |
|---:|---:|---:|---:|---:|
| 1 | 1024 | 8.10 | 7.9 | 0-1024 |
| 2 | 1024 | 83.50 | 81.5 | 1024-2048 |
| 3 | 1024 | 141.83 | 138.5 | 2048-3072 |
| 4 | 766 | 144.37 | 188.5 | 3072-3838 |
| 5 | 256 | 55.38 | 216.3 | 3838-4094 |
| 6 | 4 | 59.08 | - | 4094-4098 |

Per-token cost apparently rises by ~27x across one 4098-token request, and the last 4 tokens
take 59 s on their own. Two caveats before believing the shape:

- These timestamps are taken on the CPU between batches. `llama_context::graph_compute` calls
  `ggml_backend_sched_graph_compute_async` (`src/llama-context.cpp:3177`) and the server only
  synchronizes when it needs logits, so the CPU can run ahead of the GPU by a few submissions.
  The first interval can under-report and the tail carries the drain. The final 59 s for 4
  tokens is almost certainly that drain, not 4 tokens of work.
- The 4-token batch is also a new shape. It can trigger new Vulkan pipeline compilation for
  small-`n_rows` kernels, which `--no-warmup` skipped (the built-in warm-up is a 2-token
  decode, `common/common.cpp:1514-1549`).

Either way the run averaged 8.32 tok/s for a request with nothing to reuse. That is the
number to explain, and it is not a cache effect.

Note the batch split points 3838 and 4094: they are `4098 - (4 + n_ubatch)` and `4098 - 4`,
which is exactly the checkpoint logic at `server-context.cpp:4489-4503`. So they are not
random; the server deliberately cuts the prompt there to snapshot the state before the end.

---

## 2. The prompt-cache path in this tree (verified by reading code)

### 2.1 Defaults

`tools/server/server-task.h:80`:

```cpp
bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
```

`common/common.h:659-662`:

```cpp
int32_t n_cache_reuse       = 0;     // min chunk size to reuse from the cache via KV shifting
bool    cache_prompt        = true;  // whether to enable prompt caching
bool    cache_idle_slots    = true;  // save and clear idle slots upon starting a new task
int32_t n_ctx_checkpoints   = 32;    // max number of context checkpoints per slot
```

So on this build, **a completion request reuses a prefix across consecutive requests by
default**. No flag, no `id_slot`, no `/slots` call is required. `server_task.h:349-351` also
shows `is_stateless()` is true only for embedding and rerank, so completion slots always keep
their prompt.

### 2.2 Where n_past comes from

`tools/server/server-context.cpp:4100-4102`:

```cpp
if (slot.task->params.cache_prompt && !slot.task->is_stateless()) {
    // reuse any previously computed tokens that are common with the new prompt
    n_past = slot.prompt.tokens.get_common_prefix(input_tokens);
```

`get_common_prefix` is a token-id comparison. **Text is not compared, token ids are.** That
is why appending at a bad boundary is dangerous (section 6.2).

### 2.3 The reuse guard that actually decides

`server-context.cpp:4242` calls `slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min)`,
defined in `tools/server/server-slot-sched.cpp:13-58`:

```cpp
const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);
const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);
if (pos_min < pos_min_thold) {
    return res;
}
// ... else look for a context checkpoint ...
if (it == checkpoints.rend()) {
    res.n_past   = 0;
    res.pos_next = 0;
    return res;
}
```

`pos_min` is the start position of the *recurrent* state for this model, not the start of the
attention cache: `src/llama-memory-hybrid.cpp:175-178`

```cpp
llama_pos llama_memory_hybrid::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}
```

and `llama_memory_recurrent::seq_pos_min` returns the position of the recurrent cell
(`src/llama-memory-recurrent.cpp:434-448`).

Consequence: the recurrent state must start *strictly before* the first token that has to be
evaluated. If the new prompt's common prefix is one token shorter than the cached prompt, the
state is one token too far and cannot be used without a checkpoint. For a strict extension
with at least one new token this is always satisfied (state pos = last cached token, eval
point = one past it).

### 2.4 Does slot release invalidate the cache? No.

`server-context.cpp:686-713`:

```cpp
void release() {
    if (is_processing()) {
        ...
        // do not keep context of the child slots - the parent's context is enough
        // nor of the stateless slots - no task ever reuses it
        if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
            prompt_clear();
        }
```

A normal completion task falls through and keeps `prompt.tokens` and the KV. The log proves
it: `release` at line 52, LCP reuse 19 ms later at line 53.

### 2.5 `cache_prompt: false` is what invalidates

`server-context.cpp:4179-4181`:

```cpp
} else {
    // if we don't cache the prompt, we have to remove all previous tokens
    n_past = 0;
}
```

### 2.6 `--cache-idle-slots` does not invalidate it with `-np 1`

`server-context.cpp:1695-1706` and `1840-1860`: with `kv_unified == false` (the log says
`kv_unified = 'false'`) the idle slot is only *copied* into the RAM prompt cache; it is not
cleared. `prompt_clear()` only happens in the unified-KV branch:

```cpp
if (params_base.kv_unified) {
    // [TAG_IDLE_SLOT_CLEAR]
    slot.prompt_clear();
}
```

And the copy only happens when the slot is about to lose more than half of its context
(`server-slot-sched.cpp:423-426`, `f_keep < 0.5`). For a growing prefix `f_keep = 1.000`, so
`update_cache` is false and nothing is copied.

### 2.7 Checkpoints are the fallback for near-misses

`server-context.cpp:4375-4378` enables checkpoints when the memory can only remove full
sequences. For `qwen4exp`, `common_context_can_seq_rm` (`common/common.cpp:1591-1636`) does a
2-token probe and gets `false` from `seq_rm(0, 1, -1)` because the recurrent cell cannot roll
back (see 6.3), so the type is `FULL` and checkpoints are created.

They are cut at `n_tokens - (4 + n_ubatch)` and `n_tokens - 4` (`server-context.cpp:4489-4503`),
which is exactly the 3838 / 4094 split seen in the log. If a later prompt misses the cached
prefix by a few tokens, `get_reuse` restores one of these instead of reprocessing everything.
The cost is a full state copy (KV + recurrent state) per checkpoint, twice per chunk.

### 2.8 What the 492 s is *not*

- Not reuse-related: chunk 1 had nothing to reuse.
- Not `n_predict: 1`: the generated token is sampled but never decoded. `handle_last_sampled_token`
  (`server-context.cpp:631-684`) only adds it to the *next* batch, and the request stops first.
  The log confirms: `eval time = 0.00 ms / 1 tokens`, `stop processing: n_tokens = 4098`.
- Not slot release, `--cache-idle-slots`, or `--slot-save-path`. `--slot-save-path` only
  enables `POST /slots?action=save|restore|erase` (`server-context.cpp:5852-5877`); it has no
  effect on automatic reuse.

### 2.9 Summary: what invalidates a cached prefix

| Thing | Invalidates? | Why |
|---|---|---|
| `cache_prompt: true` (default) | no | it is the thing that enables reuse |
| `cache_prompt: false` | **yes** | `n_past = 0` (`server-context.cpp:4179-4181`) |
| slot release after the response | no | `release()` keeps the prompt for completions (`686-713`) |
| `n_predict: 0` or `1` | no | the sampled token is never decoded (`631-684`) |
| `n_predict: >= 2` | **yes** | one decoded generated token cannot be rolled back (6.3) |
| `--cache-idle-slots` (default on) | no, with `-np 1` | only *copies* to RAM unless `kv_unified` (`1854-1857`) |
| `-kvu` / unified KV | **yes, but recovers** | clears the slot and restores from the RAM copy |
| `--slot-save-path` | no | unrelated endpoint family |
| a different `id_slot` / slot | **yes** | that slot holds a different prompt |
| prompt not an extension | **yes** (down to a checkpoint) | `get_reuse` guard (`server-slot-sched.cpp:13-58`) |
| prompt identical to cached | forces 1 token | `server-context.cpp:4288-4291` |
| `n_ctx` exceeded | error | `4078-4086` |
| a second request while busy | deferred | busy slot is returned untouched (`server-slot-sched.cpp:362-364`) |

---

## 3. `--cache-reuse` and `n_cache_reuse` (verified)

Help text, `common/arg.cpp:3650-3659`:

```
{"--cache-reuse"}, "N",
"min chunk size to attempt reusing from the cache via KV shifting, requires prompt caching to be enabled (default: %d)"
```

Default is **0** (`common/common.h:659`), i.e. disabled.

Per-request field, `tools/server/server-schema.cpp:69-71`:

```cpp
add((new field_num("n_cache_reuse", params.n_cache_reuse))
    ->set_hard_limits(0, INT32_MAX)
    ->set_desc("Min chunk size to attempt reusing from the cache via KV shifting. See --cache-reuse arg"));
```

So the JSON key is exactly **`n_cache_reuse`**, integer, >= 0, default 0.

What it does, `server-context.cpp:4119-4176`: after `n_past` has been taken from the common
prefix, it walks forward over the *remaining* cached prompt and the *remaining* new prompt,
finds runs of equal tokens of length >= `n_cache_reuse`, and moves their KV cells to the new
position with `slot.mem.seq_rm` + `slot.mem.seq_add(..., kv_shift)`. That is a K-shift
(attention keys are re-rotated for the new position).

It requires `llama_memory_can_shift(...)` (`server-context.cpp:4122-4123`). For this model
`llama_memory_hybrid::get_can_shift()` returns the attention cache's answer
(`src/llama-memory-hybrid.cpp:136-139`) and `llama_kv_cache::get_can_shift()` returns true
unless the model is Step35 or uses multi-position RoPE (`src/llama-kv-cache.cpp:1244-1252`).
So it would be honoured, but:

**You do not need it, and it cannot help a growing prompt.** A prefix extension is handled by
`n_past` alone. `n_cache_reuse` only pays off when the *middle* of a prompt is shared but the
beginning changed (e.g. a different system prompt with the same document). Setting it on the
chunked build adds a scan and can only shift chunks that are already covered by `n_past`.

---

## 4. Was 492 s shader compilation? No (measured + code)

### 4.1 How compilation works in this tree

Pipelines are created lazily on the first dispatch of each (op, type, tuning) variant:

- `ggml-vulkan.cpp:894-901` - `ggml_pipeline_request_descriptor_sets` calls
  `ggml_vk_load_shaders()` if `!pipeline->compiled`.
- `ggml-vulkan.cpp:2455-2474` - the first thread to need a pipeline claims a compile task.
- `ggml-vulkan.cpp:4812-4828` - it compiles, then any other thread that needs the same
  pipeline blocks on `device->compile_cv.wait(... wait_pipeline->compiled ...)`.

So compilation is lazy but effectively synchronous for the first user, and it happens inside
the first ubatch that touches each variant. After that it never repeats.

There is also a startup warm-up, but it is only a 2-token decode (BOS + EOS), then the memory
is cleared (`common/common.cpp:1514-1549`). It compiles the decode-shaped variants, **not**
the 256-row prefill variants. That is why `--no-warmup` changes the first request but not the
steady state.

### 4.2 The measurement rules it out

The first 1024 tokens report 8.10 s and the 4-token drain reports 59 s. Any compilation cost is
inside those two intervals (all prefill variants already exist by chunk 2). 67 / 492 = 14 % at
the very worst, and realistically much less. Shader compilation cannot produce 492 s of
prefill.

The independent control agrees: `results/raw/qwen/bench2-p250k.log` shows a 5-token request at
`-c 262144` with `--no-warmup` taking `prompt_ms = 2613.4`, i.e. ~2.6 s of first-request
overhead including all compilation for its shapes. Two orders of magnitude below 492 s.

### 4.3 Instrumentation that exists in this build

- `GGML_VK_PIPELINE_STATS=<substring>` (`ggml-vulkan.cpp:6293-6296`, used at `837-874`)
  prints `ggml_vulkan: pipeline stats for <name>:` plus every executable statistic at
  pipeline creation, filtered by name substring. It only prints if the driver exposes
  `VK_KHR_pipeline_executable_properties` (`ggml-vulkan.cpp:837`), which the AMD proprietary
  driver may not.
- `GGML_VK_PERF_LOGGER=1` (`ggml-vulkan.cpp:6288`) enables per-node GPU timestamps and prints
  a table of `op: N x avg_us = total_us (GFLOPS/s)` (`ggml-vulkan.cpp:18758-18797`).
  `GGML_VK_PERF_LOGGER_CONCURRENT=1` uses a second timestamp set.
  `GGML_VK_PERF_LOGGER_FREQUENCY=N` (default 1) prints every N graphs.
  This is the tool that answers "which op owns the 120 ms/token".
- `GGML_VK_MEMORY_LOGGER=1`, `GGML_VK_SYNC_LOGGER=1`, `GGML_VK_DEBUG_MARKERS=1`.
- `-lv 4` (or 5) to see `SLT_TRC` lines such as `after context reuse, new n_past = ...`
  (`server-context.cpp:4177`) and `restored context checkpoint ...` (`4260`).

### 4.4 Why the number is suspect: the control run and the timeline

`results/raw/qwen/long-pp32k.txt` is this build, this box, this model family:

```
build_commit 7a7142b20
model        Qwen4-35B-A3B-q1-0exp.gguf   (18.26 GB, 56.4B params)
n_batch 1024  n_ubatch 256  type_k q4_0  type_v q4_0
n_gpu_layers 99  tensor_buft_overrides per_layer_token_embd=CPU  flash_attn 1
n_prompt 32768  n_gen 0
avg_ns 280697944800   avg_ts 116.7376
test_time 2026-12-07T17:25:11Z   (= 12:25 local)
```

32768 tokens in 280.7 s, with the *same* `-ub 256 -b 1024` and the *same* q4_0 KV that the
chunked run used. If prefill cost is quadratic, 4096 tokens should have cost
`280.7 / 64 = 4.4 s`; it cost 492 s, 112x more. Even against a linear reading (35 s) it is
14x more.

Timeline around the chunked run (local time):

| time | event | artifact |
|---|---|---|
| 12:25 | 32K prefill at 116.7 tok/s | `long-pp32k.txt` |
| 18:56 | reboot, `TdrDelay=60` active | `postboot-deeptest.log` |
| 19:00:18 | postboot 32K depth test starts | `gpu-tdr-and-prefill.md` |
| 19:18:50 | test wedged, killed after 75 s frozen | same |
| 19:19:31 | chunked script: `LOAD FAILED` (first start never became healthy) | `chunked-32k.log` |
| 19:20:14 | second start: `loaded` | same |
| 19:28:26 | chunk 1 done, 492 s | same |

The chunked run is the first heavy job after a device wedge, and its first server start did
not reach `/health` within 180 s. That is a strong hint that the device/driver was not in the
same state as at 12:25.

Leading mechanism (inferred, **not measured**): a prefill batch of 256 tokens routes to nearly
all 256 experts in every MoE layer (8 of 256 per token, 256 tokens), so its weight working set
per layer is the whole expert stack; decode reuses a small hot set of 8 experts per token. On
this box the model is ~20 GB against 16 GB of RAM, so that prefill working set cannot be
resident and the misses land on disk, while decode stays cached. That predicts exactly the
observed inversion: **prefill 4-8 tok/s, decode 13-25 tok/s**, when prefill is normally 5-10x
faster than decode. As an order of magnitude: the IQ1_S expert stacks are ~6 GB in total; 16
ubatches for a 4098-token chunk touch that set about 16 times, ~100 GB, which over 492 s is
~200 MB/s - an SSD number, two orders below RAM.

Two other deltas that this control does not eliminate: the bench used `q1-0exp` (Q1_0, 18.3 GB)
not `UD-IQ1_S` (19.8 GB), and it used llama-bench rather than llama-server. Section 7 gives the
experiment matrix that separates them.

---

## 5. The recipe

### 5.1 Server

```powershell
$srv = 'C:\Users\kiash\inkling-500k\build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = 'C:\Users\kiash\inkling-500k\models\qwen4\iq1s\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'

& $srv `
  -m $model `
  -ngl 99 -ot per_layer_token_embd=CPU --fit off `
  -fa on -ctk q4_0 -ctv q4_0 `
  -np 1 -c 262144 `
  -b 1024 -ub 256 -t 6 `
  --host 127.0.0.1 --port 8099
```

Notes on each decision:

- `-np 1`: one slot. With an explicit `-np`, `kv_unified` resolves to false (the failing log
  shows `n_slots = 1, kv_unified = 'false'`); keep it that way, because the unified branch is
  the one that clears idle slots. If you ever use `-np > 1`, pin the slot with
  `"id_slot": 0` or the scheduler may pick a different one.
- `-b 1024 -ub 256`: the exact batch shape that measured 116.7 tok/s in `long-pp32k.txt`.
  Do not reduce `-ub` further; it does not reduce expert working set (a 256-token batch
  already touches almost all experts) and it only adds passes.
- `--no-warmup` was removed. It is not the cause of anything here; the built-in warm-up is a
  2-token decode anyway, so it does not pre-compile the prefill variants. Chunk 1 is the
  warm-up. If you want to remove first-request variance, send one throwaway 4096-token
  prefill with `"cache_prompt": false` before the build; do not bother with `--warmup`.
- `--slot-save-path` was removed. It only enables `POST /slots?action=save|restore|erase`
  (`server-context.cpp:5852-5877`); it does not affect automatic reuse and it requires the
  directory to exist.
- `--fit off` is kept because the experiment wants the full 262144 window. Be aware it forces
  the 19.8 GB model to live partly in host memory, which is the mechanism in 4.4.

### 5.2 The build loop, text prompts

For chunk `k = 1..K`, send the **entire document prefix through the end of chunk k**, ending on
a token-safe boundary (a newline or a space after punctuation; never mid-word):

```json
{
  "prompt": "<document text from the start through the end of chunk k>",
  "n_predict": 0,
  "cache_prompt": true,
  "id_slot": 0,
  "stream": false,
  "temperature": 0
}
```

`n_predict: 0` is the key. `server-schema.cpp:46-50` documents it as "no tokens will be
generated but the prompt is evaluated into the cache", and the sample it takes is never added
to the batch (`handle_last_sampled_token` runs at the top of the *next* `update_slots`, and the
request stops first). The slot then ends with `prompt.tokens.size() == prompt length` and a KV
cache that is exactly the prompt. Ignore the one token that may appear in `content`.

After the last chunk, the KV holds the whole document. The follow-up question must also be a
strict extension of it:

```json
{
  "prompt": "<same document>\n\nQuestion: ...\nAnswer:",
  "n_predict": 48,
  "cache_prompt": true,
  "id_slot": 0,
  "temperature": 0
}
```

Only the appended question is processed (`timings.cache_n` = document length).

### 5.3 The build loop, token-id prompts (recommended for 250K+)

Tokenizer boundaries are the one way to silently lose the whole cache (6.2). Remove the risk by
tokenizing once and sending ids:

```json
POST /tokenize
{"content": "<whole document>", "add_special": true}
```

`add_special` defaults to **false** on `/tokenize` (`server-context.cpp:6430`) while
`/completion` with a string uses **true** (`server-context.cpp:2641`), so pass `true`
explicitly, once, to get the same BOS the string path would add.

Then each chunk is an exact slice of that one id array:

```json
{
  "prompt": [151646, 872, 198, ...],
  "n_predict": 0,
  "cache_prompt": true,
  "id_slot": 0,
  "stream": false
}
```

`"prompt": [ints]` is parsed as a raw token array with no extra BOS
(`server-common.cpp:1201-1212`, `1235-1249`). It also avoids re-tokenizing the whole prefix on
every request.

### 5.4 Verify every chunk

Read `timings` from the response (`server-common.cpp:149-162`):

```json
"timings": {"cache_n": 4098, "prompt_n": 4096, "prompt_ms": ..., "prompt_per_second": ...}
```

- `cache_n` = tokens reused, `prompt_n` = tokens actually decoded.
- Invariant: `cache_n + prompt_n == total prompt tokens`.
- Chunk 1: `cache_n == 0`.
- Chunk k>1: `cache_n == N(k-1)` and `prompt_n == N(k) - N(k-1)`.
- If `cache_n` drops to 0 on a chunk that should have extended the previous one, the prefix was
  broken. Check the server log for `after context reuse, new n_past = ...` at `-lv 4`
  (`server-context.cpp:4177`) or `restored context checkpoint` (`4260`).

### 5.5 Minimal smoke test (do this first, ~1 minute of GPU)

```powershell
# Use the 5.1 command with -c 8192 for this test. Two chunks of ~900 tokens.
$doc  = ('The quick brown fox jumps over the lazy dog. ' * 64)
$body = @{ prompt = $doc; n_predict = 0; cache_prompt = $true; id_slot = 0 } | ConvertTo-Json
$r1 = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 600
$body2 = @{ prompt = $doc + $doc; n_predict = 0; cache_prompt = $true; id_slot = 0 } | ConvertTo-Json
$r2 = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body2 -TimeoutSec 600
$r1.timings; $r2.timings
```

Expected: `r2.timings.cache_n == r1.timings.prompt_n` and `r2.timings.prompt_n ==` the size of
the second half. This is the end-to-end proof of the mechanism on the current build.

---

## 6. Constraints that can still bite

### 6.1 Strict token-prefix extension, with at least one new token

`n_past` is a common *prefix*, so chunk k+1 must contain chunk k as a prefix. Sending only the
new text (not the accumulated document) matches nothing and reprocesses from zero.

If the new prompt is *identical* to the cached one, the server forces one token of work
(`server-context.cpp:4288-4291`):

```
need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)
```

so always append at least one token.

### 6.2 Tokenizer boundaries

`get_common_prefix` compares ids. If appending text changes the tokenization of the *last*
token of the previous chunk (BPE merge across the cut), the LCP is 1-2 tokens short. The
recurrent state is then one token too far and `get_reuse` falls back to a checkpoint
(section 2.7), which is survivable but costs a state restore.

The failing script ended each 4096-token unit at `"... through the meadow. "` (a space after a
sentence), and the log confirms an exact 4098-token match. Do the same: cut on newlines or
after punctuation+space, never mid-word, and prefer the token-id method in 5.3.

### 6.3 Never generate two tokens in a build request

`src/llama-memory-recurrent.cpp:725`:

```cpp
cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;
```

and `n_rs_seq` is 0 by default (`llama-context.cpp:4462`) with no server CLI flag to raise it.
So `rs_max == 0` always: `seq_rm` cannot roll the recurrent state back
(`llama-memory-recurrent.cpp:248`), `llama_memory_hybrid::seq_rm` returns false immediately
(`llama-memory-hybrid.cpp:146-153`), and `get_reuse` sees `pos_min >= pos_eval` and sets
`n_past = 0`. A build request that leaves even one generated token in the KV therefore makes
the next chunk a full reprocess.

`n_predict: 0` (or 1) leaves the KV exactly at the prompt. `n_predict: 2` does not. This is the
single most important per-request setting.

### 6.4 Context limit

`slot.task->n_tokens() >= slot.n_ctx` is a hard error (`server-context.cpp:4078-4086`). With
`-c 262144` the largest chunk prefix is 262143 tokens.

### 6.5 More than one slot

With `-np > 1`, a request may land on a slot whose cached prompt is not yours. Either use
`"id_slot": 0` (parsed at `server-context.cpp:5362`) or accept the LCP-selected slot, which
will only reuse if that slot happens to hold your document. `slot_prompt_similarity` defaults
to 0.1 (`common/common.h:738`), so almost any overlap will select a slot.

### 6.6 Non-prefix edits are effectively impossible at depth

Changing one token in the middle of a 250K cached prompt makes `n_past` point before the edit,
and the recurrent state cannot roll back (6.3). A checkpoint can only help if it lies before
the edit. So the build order is fixed: once a chunk is appended, do not edit text behind it.

### 6.7 Honest limits

The mechanism works. Whether it is *usable* at 250K on this box is a separate question: the
chunked build of 32K should cost about the same total attention work as one 32K fill (sum of
`d * chunk` over chunks equals `N^2/2`), so the 12:25 control suggests ~5 minutes, while the
19:20 run implies ~1 hour. Fix the machine-state question before drawing conclusions about
chunk size.

---

## 7. What to measure next (cheapest decisive tests)

Run these on a freshly booted, idle box, one at a time.

**A. Reuse, end to end, on this build.** Section 5.5. Gate: `cache_n` on chunk 2 equals
`prompt_n` on chunk 1, and the whole 32K build lands within ~1.3x of one 32K fill (281 s at the
12:25 rate), because `sum_k d_k * chunk == N^2/2`.

**B. Depth vs machine state.** Send the same 4096-token prefill twice in one session, the
second time with a different first token so it cannot reuse. If both take the same time, the
cost is per-token work; if the second is much faster, the first was state/compilation. This is
the test that separates the two hypotheses in 4.4.

**C. Model vs server.** Repeat A with `models\qwen4\Qwen4-35B-A3B-q1-0exp.gguf`, the file that
measured 116.7 tok/s. If q1-0exp is fast and IQ1_S is slow, the problem is the quant's Vulkan
path, not the server.

**D. Disk vs GPU.** During A, sample:
`Get-Counter '\Process(llama-server)\IO Read Bytes/sec','\Memory\Pages/sec' -SampleInterval 1`.
Tens of MB/s of file reads during prefill confirms expert streaming from disk (4.4). If it is
near zero, run with `GGML_VK_PERF_LOGGER=1` and find the op that owns the 120 ms/token.

**E. Checkpoint cost.** Compare `-ctxcp 0` with the default 32 at 32K. The default makes two
full state copies per chunk (2.7). At 250K that is multiple GB per chunk; if E shows it
matters, build with `-ctxcp 0` and only turn checkpoints back on for interactive serving.

---

## 8. Verified vs inferred

Verified by reading this tree:

- `cache_prompt` defaults true; `n_cache_reuse` defaults 0 and its JSON key; `n_predict: 0`
  semantics; `id_slot` key; `cache_n`/`prompt_n` in the response.
- `n_past` = common token prefix; the `pos_min < pos_eval` guard; hybrid `seq_pos_min` is the
  max of attention and recurrent minima; `rs_max == 0` when `n_rs_seq == 0`.
- `release()` keeps the prompt for completion tasks; `cache_prompt: false` clears `n_past`;
  `--cache-idle-slots` only clears with unified KV; `--slot-save-path` is unrelated.
- Checkpoints are enabled for this model and are cut at `4+n_ubatch` and `4` before the end.
- Vulkan pipelines compile lazily on first dispatch and block the caller; the startup warm-up
  is a 2-token decode only.
- `GGML_VK_PIPELINE_STATS` and `GGML_VK_PERF_LOGGER` exist and what they print.

Verified from raw artifacts:

- Chunk 2 reused 4098 tokens (`f_sim 0.500`, `f_keep 1.000`, `progress 0.62`), and chunk 1
  produced 8.32 tok/s with the first 1024 tokens at 126 tok/s.
- A 32K prefill with the same batch/KV flags measured 116.7 tok/s on this box at 12:25.
- The chunked run started 2 minutes after a wedge and its first start failed to become healthy.

Inferred, not measured:

- The cause of the 492 s. Section 4.4 lists the leading mechanism (expert weights streaming
  from disk because the model is larger than RAM, made maximal by 256-token prefill batches)
  and section 7 gives the tests that confirm or kill it.
- That a chunked build of N tokens costs about the same total attention work as one N-token
  fill. This follows from `sum_k d_k * chunk = N^2/2`, but it has not been measured here.

---

## Appendix: code map

| What | Where |
|---|---|
| `cache_prompt` default true | `tools/server/server-task.h:80`, `common/common.h:660` |
| `n_cache_reuse` default 0 | `common/common.h:659`, `tools/server/server-task.h:92` |
| `--cache-reuse` help | `common/arg.cpp:3650-3659` |
| JSON key `n_cache_reuse` | `tools/server/server-schema.cpp:69-71` |
| JSON key `n_predict: 0` doc | `tools/server/server-schema.cpp:46-50` |
| JSON key `id_slot` | `tools/server/server-context.cpp:5362` |
| `n_past` from common prefix | `tools/server/server-context.cpp:4100-4102` |
| K-shift reuse | `tools/server/server-context.cpp:4119-4176` |
| reuse validity guard | `tools/server/server-slot-sched.cpp:13-58` |
| hybrid `seq_pos_min` | `src/llama-memory-hybrid.cpp:175-178` |
| recurrent `seq_pos_min` | `src/llama-memory-recurrent.cpp:434-448` |
| recurrent rollback limit | `src/llama-memory-recurrent.cpp:248`, `725` |
| `release()` keeps prompt | `tools/server/server-context.cpp:686-713` |
| checkpoint cut points | `tools/server/server-context.cpp:4489-4503` |
| batch fill to `n_batch` | `tools/server/server-context.cpp:4438` |
| `cache_n` / `prompt_n` | `tools/server/server-common.cpp:149-162` |
| token array prompt | `tools/server/server-common.cpp:1201-1249` |
| `/tokenize` add_special default false | `tools/server/server-context.cpp:6430` |
| lazy pipeline compile | `ggml/src/ggml-vulkan/ggml-vulkan.cpp:894-901`, `2455-2474`, `4812-4828` |
| pipeline stats env | `ggml/src/ggml-vulkan/ggml-vulkan.cpp:6293-6296`, `837-874` |
| perf logger env + print | `ggml/src/ggml-vulkan/ggml-vulkan.cpp:6288-6301`, `18758-18797` |
| warm-up is 2 tokens | `common/common.cpp:1514-1549` |
