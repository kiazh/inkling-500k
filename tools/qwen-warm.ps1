# Warm-decode probe: does decode speed climb as expert pages enter the file cache?
param([int]$Ctx = 262144, [int]$N = 32, [int]$Rounds = 4)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$log = Join-Path $root 'results\raw\qwen\warm.log'
$jsonl = Join-Path $root 'results\raw\qwen\warm.jsonl'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
function Stop-Srv { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 3 }

$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'
Stop-Srv
$args = @('-m', $model, '-ngl', '99', '-ot', 'exps=CPU', '-ot', 'per_layer_token_embd=CPU',
    '--fit', 'off', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-np', '1', '-t', '6',
    '-ub', '512', '-b', '2048', '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx")
Note "start ctx=$Ctx"
$p = Start-Process -FilePath $srv -ArgumentList $args -RedirectStandardOutput (Join-Path $root 'results\raw\qwen\warm-server.log') -RedirectStandardError (Join-Path $root 'results\raw\qwen\warm-server.log.err') -PassThru -WindowStyle Hidden
$ok = $false
for ($i = 0; $i -lt 120; $i++) { Start-Sleep -Seconds 2; if ($p.HasExited) { break }; try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {} }
if (-not $ok) { Note 'LOAD FAILED'; Get-Content (Join-Path $root 'results\raw\qwen\warm-server.log') -Tail 20 | ForEach-Object { Note "  | $_" }; Stop-Srv; exit 2 }
Note 'ready'

$prompt = 'Explain in detail how a modern CPU cache hierarchy works, including L1, L2, L3, TLB, and how prefetchers hide DRAM latency.'
$body = @{ prompt = $prompt; n_predict = $N; temperature = 0; cache_prompt = $false } | ConvertTo-Json
for ($r = 1; $r -le $Rounds; $r++) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $res = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -TimeoutSec 1800 -ContentType 'application/json' -Body $body
        $sw.Stop()
        $t = $res.timings
        $mem = Get-CimInstance Win32_OperatingSystem
        $rec = @{ round = $r; ctx = $Ctx; n = $N; prompt_n = $t.prompt_n
            prefill_tps = [math]::Round($t.prompt_per_second, 2); pred_n = $t.predicted_n
            pred_tps = [math]::Round($t.predicted_per_second, 2); pred_ms = [math]::Round($t.predicted_ms, 1)
            free_gb = [math]::Round($mem.FreePhysicalMemory / 1MB, 2); wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 1) }
        ($rec | ConvertTo-Json -Compress) | Out-File $jsonl -Append -Encoding utf8
        Note ("round $r  decode=$($rec.pred_tps) tok/s  prefill=$($rec.prefill_tps) tok/s  free=$($rec.free_gb) GB")
    } catch { Note "round $r failed: $($_.Exception.Message)"; if ($p.HasExited) { break } }
}
Note 'DONE'
Stop-Srv
