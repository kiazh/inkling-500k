# Is the ctx-scaling CPY/GATED_DELTA_NET blowup caused by the quantized KV path?
# Profile the same model at the same window with q4_0 vs f16 KV, and diff the kernels
# that grew 30-40x between ctx 2048 and 262144 in earlier runs.
param(
    [int]$Ctx = 65536,
    [string]$CtK = 'q4_0',
    [string]$Tag = '',
    [int]$Ncmoe = 0
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\iq1s\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'
if ($Tag -eq '') { $Tag = "$CtK-$Ctx-n$Ncmoe" }
$log = Join-Path $root "results\raw\qwen\kvprof-$Tag.log"
$err = "$log.err"

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 3
$env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM = '1'
$env:GGML_VK_PERF_LOGGER = '1'

$a = @('-m', $model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '--fit', 'off',
    '-fa', 'on', '-ctk', $CtK, '-ctv', $CtK, '-np', '1', '-t', '6',
    '-ub', '256', '-b', '1024', '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx")
if ($Ncmoe -gt 0) { $a += @('-ncmoe', "$Ncmoe") }
$p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $log -RedirectStandardError $err
$ok = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 2
    if ($p.HasExited) { break }
    try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
}
if (-not $ok) { "kv=$CtK ctx=$Ctx LOAD FAILED"; Get-Content $err -Tail 6; exit 1 }

$b = @{ prompt = 'Explain how a Kalman filter works.'; n_predict = 8; temperature = 0 } | ConvertTo-Json
$null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 900
$sw = [Diagnostics.Stopwatch]::StartNew()
$r = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 900
$sw.Stop()
Get-Process llama-server | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

$t = Get-Content $err -ErrorAction SilentlyContinue
$idx = ($t | Select-String -Pattern "Vulkan Timings" | Select-Object -Last 1).LineNumber
$total = 0.0; $rows = @()
if ($idx) {
    foreach ($line in ($t | Select-Object -Skip ($idx - 1))) {
        if ($line -match '=\s*([\d.]+)\s*us') { $total += [double]$Matches[1] }
        if ($line -match '^(CPY|GATED_DELTA_NET|FLASH_ATTN_EXT|LIGHTNING_INDEXER):') { $rows += $line.Trim() }
        if ($line -match '^MUL_MAT_ID') { $rows += $line.Trim() }
    }
}
"=== kv=$CtK ctx=$Ctx  decode={0:N2} tok/s  kernel_total={1:N2} ms" -f $r.timings.predicted_per_second, ($total / 1000)
$rows | ForEach-Object { "  $_" }
