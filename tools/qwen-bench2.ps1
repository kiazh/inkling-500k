# Qwen4 measurement harness v2 - correct for the real 21.8 GiB layout.
#
# Layout facts this script encodes (measured, see results/raw/qwen/budget.txt):
#   shard 1 (11.06 GiB): attn 0.75, routed exps 9.09, shared exps 0.13, embd 0.60, other 0.42
#   shard 2 (10.73 GiB): per_layer_token_embd = 160M x 128 Q4_0 table, GET_ROWS (random 72 B/token)
#
# Policy:
#   GPU  <- attn + shared experts + embeddings + norms  (~2.0 GiB) + KV
#   CPU  <- routed experts (9.09 GiB, 8/256 used per token)
#   mmap <- per_layer_token_embd (file-backed, evictable, sparse reads)
#
# Hard-won flags:
#   --fit off   otherwise llama.cpp silently shrinks -c to fit VRAM and
#               reports a fast number at a context we did not ask for
#   mmap ON     the 10.7 GiB table must stay file-backed, never anonymous RAM
param(
    [ValidateSet('probe', 'bench')] [string]$Mode = 'bench',
    [int]$Ctx = 262144,
    [int]$NPredict = 64,
    [string]$Tag = 'v2',
    [string]$Threads = '6',
    [string]$Ubatch = '512',
    [string]$Batch = '2048'
)

$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$bin = Join-Path $root 'build\llama-qwen4\build-vulkan\bin'
$srv = Join-Path $bin 'llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$out = Join-Path $root 'results\raw\qwen'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log = Join-Path $out "bench2-$Tag.log"
$jsonl = Join-Path $out 'bench2.jsonl'
$slog = Join-Path $out "server2-$Tag.log"

function Note($s) {
    $line = "$(Get-Date -Format o) $s"
    $line | Out-File $log -Append -Encoding utf8
    Write-Host $line
}
function Row($obj) {
    ($obj | ConvertTo-Json -Compress -Depth 6) | Out-File $jsonl -Append -Encoding utf8
}
function Stop-Srv {
    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 3
}

if (-not (Test-Path $srv)) { Note "missing $srv"; exit 1 }

# --- offload policy: everything except routed experts and the sparse PLE table ---
$common = @(
    '-m', $model,
    '-ngl', '99',
    '-ot', 'exps=CPU',
    '-ot', 'per_layer_token_embd=CPU',
    '--fit', 'off',
    '-fa', 'on',
    '-ctk', 'q8_0', '-ctv', 'q8_0',
    '-np', '1',
    '-t', $Threads,
    '-ub', $Ubatch, '-b', $Batch,
    '--no-warmup',
    '--host', '127.0.0.1', '--port', '8099'
)

Note "MODE=$Mode CTX=$Ctx TAG=$Tag"
Note ("args: " + ($common -join ' '))
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'

Stop-Srv
$free0 = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2)
Note "free RAM before load: $free0 GB"

$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath $srv -ArgumentList ($common + @('-c', "$Ctx")) -RedirectStandardOutput $slog -RedirectStandardError "$slog.err" -PassThru -WindowStyle Hidden
Note "pid=$($p.Id) ctx=$Ctx"

$ok = $false
for ($i = 0; $i -lt 180; $i++) {
    Start-Sleep -Seconds 2
    if ($p.HasExited) { break }
    try {
        $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8099/health' -TimeoutSec 3
        if ($h.status -eq 'ok') { $ok = $true; break }
    } catch { }
}
$loadS = [math]::Round($sw.Elapsed.TotalSeconds, 1)
if (-not $ok) {
    Note "LOAD FAILED after ${loadS}s (exited=$($p.HasExited))"
    if (Test-Path $slog) { Get-Content $slog -Tail 25 | ForEach-Object { Note "  srv| $_" } }
    if (Test-Path "$slog.err") { Get-Content "$slog.err" -Tail 15 | ForEach-Object { Note "  err| $_" } }
    Row @{ tag = $Tag; mode = $Mode; ctx = $Ctx; ok = $false; phase = 'load'; load_s = $loadS }
    Stop-Srv
    exit 2
}

$free1 = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2)
$vram = (Get-CimInstance Win32_VideoController | Select-Object -First 1).AdapterRAM
Note "LOADED in ${loadS}s  free RAM $free1 GB"

# pull the honest allocation report out of the server log
if (Test-Path $slog) {
    Select-String -Path $slog -Pattern 'offloaded|model size|KV self|KV buffer|compute buffer|n_ctx|type  =|assigned to device|CPU_Mapped|graph splits|n_layer' -ErrorAction SilentlyContinue |
        Select-Object -Last 22 | ForEach-Object { Note "  alloc| $($_.Line.Trim())" }
}
Row @{ tag = $Tag; mode = $Mode; ctx = $Ctx; ok = $true; phase = 'load'; load_s = $loadS; free_ram_gb = $free1 }
Note "server ready"

if ($Mode -eq 'probe') {
    $props = Invoke-RestMethod -Uri 'http://127.0.0.1:8099/props' -TimeoutSec 20
    Note ("props.n_ctx=" + $props.default_generation_settings.n_ctx)
    Note ("model=" + $props.model_path)
    try {
        $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8099/completion' -Method Post -TimeoutSec 900 `
            -ContentType 'application/json' `
            -Body (@{ prompt = 'The capital of France is'; n_predict = 8; temperature = 0; cache_prompt = $false } | ConvertTo-Json)
        Note ("short gen text: " + ($r.content -replace "[\r\n]+", ' '))
        Note ("timings: prompt_n=$($r.timings.prompt_n) prompt_ms=$([math]::Round($r.timings.prompt_ms,1)) pred_n=$($r.timings.predicted_n) pred_ms=$([math]::Round($r.timings.predicted_ms,1)) pred_tps=$([math]::Round($r.timings.predicted_per_second,2))")
        Row @{ tag = $Tag; mode = 'probe'; ctx = $Ctx; ok = $true; phase = 'gen'; pred_tps = [math]::Round($r.timings.predicted_per_second, 2); pred_ms = [math]::Round($r.timings.predicted_ms, 1) }
    } catch {
        Note "gen failed: $($_.Exception.Message)"
        Row @{ tag = $Tag; mode = 'probe'; ctx = $Ctx; ok = $false; phase = 'gen'; error = $_.Exception.Message }
    }
    Stop-Srv
    exit 0
}

# --- bench: one prompt per window, no cache reuse, measured token counts ---
$unit = 'The quick brown fox jumps over the lazy dog and keeps running through the meadow. '
$unitToks = 17
function MakePrompt([int]$target) {
    $n = [math]::Ceiling($target / $unitToks)
    return ($unit * $n)
}

$windows = @()
foreach ($w in @(16384, 65536, 131072, 262144, 524288)) { if ($w -le $Ctx) { $windows += $w } }
if ($windows.Count -eq 0) { $windows = @($Ctx) }

foreach ($w in $windows) {
    if ($p.HasExited) { Note "server died before window $w"; break }
    $prompt = MakePrompt $w
    Note "window request=$w chars=$($prompt.Length)"
    $body = @{ prompt = $prompt; n_predict = $NPredict; temperature = 0; cache_prompt = $false; stop = @() } | ConvertTo-Json
    $sw2 = [Diagnostics.Stopwatch]::StartNew()
    try {
        $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8099/completion' -Method Post -TimeoutSec 7200 -ContentType 'application/json' -Body $body
        $sw2.Stop()
        $t = $r.timings
        $rec = @{
            tag = $Tag; mode = 'bench'; ctx = $Ctx; window_req = $w
            prompt_n = $t.prompt_n; prompt_ms = [math]::Round($t.prompt_ms, 1); prompt_tps = [math]::Round($t.prompt_per_second, 2)
            pred_n = $t.predicted_n; pred_ms = [math]::Round($t.predicted_ms, 1); pred_tps = [math]::Round($t.predicted_per_second, 2)
            wall_s = [math]::Round($sw2.Elapsed.TotalSeconds, 1); ok = $true
            free_ram_gb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2)
        }
        Row $rec
        Note ("RESULT w=$w prompt_n=$($t.prompt_n) prefill=$([math]::Round($t.prompt_per_second,1)) tok/s decode=$([math]::Round($t.predicted_per_second,2)) tok/s pred_n=$($t.predicted_n)")
        Note ("  sample: " + (($r.content -replace "[\r\n]+", ' ').Substring(0, [math]::Min(120, ($r.content -replace "[\r\n]+", ' ').Length))))
    } catch {
        $sw2.Stop()
        $msg = $_.Exception.Message
        Note "window $w FAILED after $([math]::Round($sw2.Elapsed.TotalSeconds,1))s: $msg"
        Row @{ tag = $Tag; mode = 'bench'; ctx = $Ctx; window_req = $w; ok = $false; wall_s = [math]::Round($sw2.Elapsed.TotalSeconds, 1); error = $msg }
        if ($p.HasExited) { Note 'server exited -> stop'; break }
    }
    Start-Sleep -Seconds 2
}

if (Test-Path $slog) { Get-Content $slog -Tail 8 | ForEach-Object { Note "  srv| $_" } }
Stop-Srv
Note 'DONE'
