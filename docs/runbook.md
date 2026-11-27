# Runbook — measured Inkling 2 Mini runs

All commands are PowerShell from the repo root. Paths and revisions are pinned in
`configs/experiment.example.json` and `docs/environment.md`. No command in this runbook
modifies drivers, kernel settings, or the system page file.

## 0. Evidence format

Machina's existing benchmark ledger (`machina.bench.ledger.RunRecord`) is the evidence
format. It is append-only JSONL and already records task identity, harness/model, wall
time, tokens in/out, peak context, and artifacts. The inference-specific fields
(prefill/decode split, VRAM, RAM, page-file delta, failure class) are carried in the
record's free-form `artifacts` object rather than changing Machina's schema.

The Machina smoke test used to validate the harness is:

```powershell
cd C:\Users\kiash\machina
.\.venv\Scripts\python.exe -m pytest tests/test_bench_ledger.py -q
```

Observed: 7 passed. Machina is an agent harness; it does not cold-prefill raw 500K
prompts and has no GPU/RAM/swap sampler. Those metrics are collected alongside the run
from llama.cpp's native timings and Windows performance counters, as described below.

## 1. Pinned inputs

```text
llama.cpp b12810, commit ca123ba76, Windows x64 Vulkan prebuilt
model: models/Inkling-2-Mini-UD-IQ2_XXS.gguf
       HF LFS sha256 2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544
```

Verify before a run:

```powershell
.\build\b12810-vulkan\llama-cli.exe --version
Get-FileHash .\models\Inkling-2-Mini-UD-IQ2_XXS.gguf -Algorithm SHA256
```

## 1b. Patched build (optional, measured branch)

The compact-bias experiment is reproducible from the committed patch:

```powershell
C:\msys64\usr\bin\pacman.exe -S --noconfirm `
  mingw-w64-ucrt-x86_64-vulkan-headers `
  mingw-w64-ucrt-x86_64-vulkan-loader `
  mingw-w64-ucrt-x86_64-spirv-headers `
  mingw-w64-ucrt-x86_64-shaderc

git init build\llama-patched
cd build\llama-patched
git remote add origin https://github.com/ggml-org/llama.cpp.git
git fetch --depth 1 origin ca123ba76311290ec6ab041dd2058fed8d9f03d2
git checkout FETCH_HEAD
git apply ..\..\patches\inkling-compact-bias-b12810.patch
```

Configure and build with the MSYS2 UCRT64 toolchain and the VS-bundled CMake/Ninja:

```powershell
$env:PATH = 'C:\msys64\ucrt64\bin;C:\Users\kiash\AppData\Local\MachinaBuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;C:\Users\kiash\AppData\Local\MachinaBuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;' + $env:PATH
cmake -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON `
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF `
  -DVulkan_INCLUDE_DIR=C:/msys64/ucrt64/include `
  -DVulkan_LIBRARY=C:/msys64/ucrt64/lib/libvulkan-1.dll.a `
  -DVulkan_GLSLC_EXECUTABLE=C:/msys64/ucrt64/bin/glslc.exe `
  -DCMAKE_PREFIX_PATH=C:/msys64/ucrt64
cmake --build build-vulkan --target llama-server llama-cli -j 6
```

Measured: 32K q8 prefill 28.9 tok/s vs 23.6 stock (+22%). It is not promoted; use
`build/b12810-vulkan` for the reference result.

## 2. Build the real prompt fixture

`build/2600.txt` is the GITenberg mirror of Project Gutenberg's *War and Peace*
(public domain, 3,226,652 bytes). It is a real document, not repeated synthetic text.
The performance prompt is a prefix of the book plus one instruction at the end.
Prompt contents are git-ignored.

Count tokens with the model's own tokenizer:

```powershell
.\build\b12810-vulkan\llama-tokenize.exe `
  -m .\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  -f .\fixtures\prompt-500k.txt --show-count
```

`llama-tokenize` adds BOS by default; use `--no-bos` when the chat template supplies
special tokens. The authoritative processed count is the server's `timings.prompt_n`
for the exact request, not the offline count.

Cut the book so the *rendered chat prompt* is at least 500,000 tokens and at most
500,256 tokens (`-c 500512`). The final fixture hash and token count are recorded in
`results/manifest.json`.

## 3. Launch the server with telemetry

Start `typeperf` first so the load peak is captured. `llama-server` is started once per
cold run and is not reused between cold runs.

```powershell
$root = 'C:\Users\kiash\inkling-500k'
$ts   = Get-Date -Format 'yyyyMMdd-HHmmss'
$tag  = "cold-4k-$ts"
$log  = "$root\results\raw\$tag"
New-Item -ItemType Directory -Force $log | Out-Null

$counters = @(
  '\Process(llama-server)\Working Set',
  '\Process(llama-server)\Private Bytes',
  '\Process(llama-server)\Page File Bytes',
  '\Process(llama-server)\Page File Bytes Peak',
  '\GPU Process Memory(*)\Dedicated Usage',
  '\GPU Adapter Memory(*)\Dedicated Usage',
  '\Memory\Available Bytes',
  '\Memory\Pages Input/sec',
  '\Paging File(_Total)\% Usage'
)
$tpArgs = @($counters | ForEach-Object { '"' + $_ + '"' }) + @(
  '-sc','100000','-si','1','-f','CSV','-o',"$log\counters.csv"
)
$tp = Start-Process typeperf -ArgumentList $tpArgs -NoNewWindow -PassThru

$serverArgs = @(
  '-m', "$root\models\Inkling-2-Mini-UD-IQ2_XXS.gguf",
  '-c', '4096',
  '-ngl', '99',
  '-fa', 'on',
  '-ctk', 'f16', '-ctv', 'f16',
  '-b', '2048', '-ub', '512',
  '--no-context-shift',
  '--jinja',
  '--metrics',
  '--slots',
  '--ctx-checkpoints', '0',
  '-np', '1',
  '--host', '127.0.0.1', '--port', '8091',
  '--log-file', "$log\server.log",
  '--log-timestamps'
)
$sw = [Diagnostics.Stopwatch]::StartNew()
$server = Start-Process "$root\build\b12810-vulkan\llama-server.exe" `
  -ArgumentList $serverArgs -NoNewWindow -PassThru `
  -RedirectStandardOutput "$log\stdout.log" `
  -RedirectStandardError  "$log\stderr.log"
$server.Id | Set-Content "$log\server.pid"

# wait for health
do {
  Start-Sleep -Milliseconds 500
  try { $h = Invoke-RestMethod 'http://127.0.0.1:8091/health' -TimeoutSec 2 } catch { $h = $null }
} until ($h.status -eq 'ok' -or $sw.Elapsed.TotalMinutes -gt 30)
$sw.Stop()
"load_s=$([math]::Round($sw.Elapsed.TotalSeconds,2))" | Set-Content "$log\load.txt"
```

For the 500K case use `-c 500512` and the KV/offload flags selected by the ladder.
`--swa-full` is deliberately **not** set: the 40 local visits must stay bounded at 1024
tokens. `--ctx-checkpoints 0` avoids extra context snapshots at 500K.

## 3a. Budget

`configs/budget.json` sets 90 minutes per run, 240 minutes total, 512 MiB page-file growth
and no OS/driver/global-swap changes. A 500K cold prefill exceeds this ceiling and is
blocked, not failed. A timeout is recorded as a timeout.

## 3b. Watchdog

Long prefills can look hung because llama.cpp reports progress only every 2,048
tokens. Start the watchdog as a job immediately after the server process exists:

```powershell
$wd = Start-Job -FilePath .\scripts\watchdog.ps1 `
  -ArgumentList $srv.Id, "$log\stderr.log", 5, 512, 10
```

It kills the server and writes `watchdog.txt` if the log stops growing for 5 minutes or
if page-file usage grows by more than 512 MiB. Stop and remove it after the request:

```powershell
Stop-Job $wd -ErrorAction SilentlyContinue
Remove-Job $wd -Force -ErrorAction SilentlyContinue
```

The 32K q4 run used this watchdog; it did not fire. The 32K q8/f16 runs showed that a
23-minute rung is normal for this build, not a hang.

## 4. Cold request (no prefix reuse)

`cache_prompt=false` and a fresh server process are the two independent guards against
prefix reuse. `return_progress=true` emits prompt progress; `timings_per_token=true`
emits per-step timings.

```powershell
$book = Get-Content "$root\fixtures\prompt-500k.txt" -Raw
$messages = @(@{ role='user'; content=$book })
$body = @{
  model='inkling'; messages=$messages
  max_tokens=256; temperature=0.0; top_p=1.0; top_k=0; min_p=0.0; seed=42
  stream=$true; stream_options=@{ include_usage=$true }
  cache_prompt=$false; timings_per_token=$true; return_progress=$true
} | ConvertTo-Json -Depth 8 -Compress
[IO.File]::WriteAllText("$log\request.json", $body, [Text.UTF8Encoding]::new($false))

$client = [Net.Http.HttpClient]::new()
$client.Timeout = [TimeSpan]::FromHours(12)
$req = [Net.Http.HttpRequestMessage]::new('POST','http://127.0.0.1:8091/v1/chat/completions')
$req.Content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
$swReq = [Diagnostics.Stopwatch]::StartNew()
$resp = $client.SendAsync($req, [Net.Http.HttpCompletionOption]::ResponseHeadersRead).Result
$reader = [IO.StreamReader]::new($resp.Content.ReadAsStreamAsync().Result)
$events = [Collections.Generic.List[string]]::new()
while (($line = $reader.ReadLine()) -ne $null) {
  if ($line.StartsWith('data: ')) {
    $events.Add(('{0:F3}`t{1}' -f $swReq.Elapsed.TotalSeconds, $line.Substring(6)))
  }
}
$swReq.Stop()
$events | Set-Content "$log\sse.tsv"
```

The final SSE object contains `timings` and `usage`. Required checks:

- `timings.prompt_n + timings.cache_n` equals the token count from `/tokenize` of the
  rendered prompt.
- `timings.cache_n == 0` for the cold performance run.
- `timings.prompt_n + timings.cache_n + timings.predicted_n <= 500512`.
- no `context shift` line in `server.log`.
- decode stops at 256 tokens or EOS; if EOS, the token count is recorded, not hidden.
- output is non-empty and non-finite/NaN output is a quality failure.

`TTFT` is the first `content` event timestamp after the request. `prefill_s` is
`timings.prompt_ms / 1000`; `decode_s` is `timings.predicted_ms / 1000`. End-to-end cold
time is `load_s + prefill_s + decode_s` (plus request overhead).

## 5. Stop telemetry and preserve raw evidence

```powershell
try { Stop-Process -Id (Get-Content "$log\server.pid") -Force } catch {}
try { Stop-Process -Id $tp.Id -Force } catch {}
Copy-Item "$root\models\Inkling-2-Mini-UD-IQ2_XXS.gguf.sha256" "$log\" -ErrorAction SilentlyContinue
```

`counters.csv` is sampled at 1 s; the peak between samples can be missed. GPU process
memory is summed over the LUID instances that carry the server PID; the AMD adapter LUID
is `0x00000000_0x00010f04` on this host. Page-file percentage is system-wide.

## 6. Ladder and promotion rule

Run 4K, 32K, 64K, 128K, 256K, then 500K. At each rung:

1. Fit check: server starts, KV allocation is printed, no OOM.
2. Correctness smoke: short prompt answer is coherent, no NaN.
3. Cold run with 256 generated tokens and `cache_n=0`.
4. Record peak VRAM/RAM/page-file and prefill/decode.

Advance only if the previous rung completed without allocation failure, swap growth, or
truncation. If a rung fails, try the lowest-cost change in this order:

1. KV precision: f16 -> q8_0 -> q4_0 (K and V separately; confirm the Vulkan FA path).
2. KV placement: `--no-kv-offload` (KV in host RAM) before moving whole layers.
3. Expert/weight placement: `--n-cpu-moe N` or `--override-tensor` for selected experts.
4. Layer offload: `-ngl N` only if the above cannot fit.
5. Microbatch: 512 -> 256 -> 128 if prefill scratch is the allocation failure.

Do not change more than one variable at a time.

## 7. Retrieval protocol (separate from the forced-length run)

Use the same 500K document with inserted unique facts at 5%, 25%, 50%, 75%, 95% depth:

- 5 single-needle questions (one per depth),
- 2 multi-hop questions joining facts at separated depths,
- 2 hard-distractor questions with near-duplicate names/numbers,
- 1 real-document question answerable from the book itself.

Greedy decoding, short answer budget (32 tokens), `cache_prompt=true` so the common
prefix is reused after the first cold query. This is explicitly labelled as a retrieval
run, not a cold prefill result. Score exact/contains match; report per-category results
and failures, not an aggregate alone.

## 7b. 500K allocation-only check

This check loads the 500K context and stops; it is not a cold prefill result.

```powershell
.\build\b12810-vulkan\llama-server.exe `
  -m .\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  -c 500512 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 `
  -b 2048 -ub 256 -np 1 --n-cpu-moe 14 `
  --no-context-shift --jinja --ctx-checkpoints 0 `
  --host 127.0.0.1 --port 8091
```

Wait for `/health`, record `KV buffer size`, `compute buffer size`, `splits`, adapter
dedicated usage, and page-file delta, then stop. Observed at ub256: KV 4,401 + 56 MiB,
compute 3,246 MiB, 62 splits, adapter 9,501 MiB, page-file delta 0. At ub1024 the compute
buffer is 5,621 MiB and the page file grew 233 MiB. Neither is a cold run.

A full 500K prefill from this configuration was attempted once and failed at 17.6% by
capacity spill; see 7c. Do not repeat it without a changed memory budget. The measured
32K curve also did not meet the guide's timing gate.

## 7c. Approved 500K cold configuration (attempted, failed)

**Result:** `cold-500k-q4-ub256-ncmoe14-t8` failed at 88,064 / 500,010 tokens (17.6%)
after 8,504 s with `vk::Queue::submit: ErrorDeviceLost`. Shared GPU memory peaked at
4,120 MiB, available RAM at 155 MiB, hard faults at 53,171/s, page-file +250 MiB. The
watchdog did not fire. Do not repeat this run on this host without removing the compute
arena or moving to a >=16 GB GPU.

Operator-approved 2026-11-27, 1,800-minute ceiling. Stock control, no model replacement:

```powershell
$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'
.\build\b12810-vulkan\llama-server.exe `
  -m .\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  -c 500512 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 `
  -b 2048 -ub 256 -np 1 --n-cpu-moe 14 -t 8 -tb 12 `
  --no-context-shift --jinja --ctx-checkpoints 0 `
  --metrics --slots --host 127.0.0.1 --port 8091
```

Watchdog: `StallMinutes=15`, `DeadlineMinutes=1800`, `PagefileGrowthMiB=512`.
Request: `cache_prompt=false`, `n_predict=256`, `return_progress=true`,
`timings_per_token=true`. Expected rendered prompt 500,010 tokens. A timeout is a timeout,
not an allocation failure. This is the last stock control before any model-side quant
experiment.

Measured before launch: the same placement decodes at 13.5 tok/s at 4K (8 threads) and
prefills at 19.5 tok/s over the first 2K tokens at 500K context, with 62 graph splits,
KV 4,401 + 56 MiB, compute 3,246 MiB. The 30-hour deadline is the ceiling; a page-file
growth above 512 MiB is a swap failure, not a slow run. Launched as
`cold-500k-q4-ub256-ncmoe14-t8` via `scripts/run-cold.ps1`.

## 8. Failure categories

`load`, `allocation`, `swap`, `prefill_timeout`, `decode`, `truncation`, `quality`.
A run that cannot start is recorded as a failure with the category and the exact log
line, never as a zero or an estimate.
