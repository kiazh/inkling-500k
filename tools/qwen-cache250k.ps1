# Trade KV precision against expert-cache size at a 250K window.
# f16 KV is fastest per token but costs 5.4 GiB at 262144; q8_0 costs 2.7. Whatever is
# not used by KV can hold hot experts (GPU cache) or pinned layers.
param(
    [string]$CtK = 'q8_0',
    [int]$Ctx = 262144,
    [int]$Cache = 3584,
    [int]$Ncmoe = 8,
    [int]$NPredict = 48
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$log = Join-Path $root 'results\raw\qwen\cache250k.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
function Stop-Srv { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 3 }
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'
$tag = "$CtK`_c$Cache`_n$Ncmoe"

Stop-Srv
$a = @('-m', $model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU',
    '--fit', 'off', '-fa', 'on', '-ctk', $CtK, '-ctv', $CtK, '-np', '1', '-t', '6',
    '-ub', '256', '-b', '1024', '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx")
if ($Ncmoe -gt 0) { $a += @('-ncmoe', "$Ncmoe") } else { $a += @('-ot', 'exps=CPU') }
if ($Cache -gt 0) { $a += @('--moe-cache-mib', "$Cache", '--moe-cache-cpu-share', '0') }

$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root "results\raw\qwen\c250-$tag.log") `
    -RedirectStandardError (Join-Path $root "results\raw\qwen\c250-$tag.log.err")
$ok = $false
for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep -Seconds 2
    if ($p.HasExited) { break }
    try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
}
if (-not $ok) {
    Note "== $tag LOAD FAILED"
    Get-Content (Join-Path $root "results\raw\qwen\c250-$tag.log.err") -Tail 8 | ForEach-Object { Note "   | $_" }
    exit 2
}
Note ("== $tag loaded in {0:N0}s" -f $sw.Elapsed.TotalSeconds)

$body = @{ prompt = 'Explain how a Kalman filter blends a gyroscope and an accelerometer.'; n_predict = $NPredict; temperature = 0 } | ConvertTo-Json
$null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 1800
$vals = @()
for ($r = 1; $r -le 2; $r++) {
    $res = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 1800
    $vals += [double]$res.timings.predicted_per_second
}
Note ("== $tag decode {0:N2} tok/s (shallow prompt, full-size KV)" -f (($vals | Measure-Object -Average).Average))
Stop-Srv
