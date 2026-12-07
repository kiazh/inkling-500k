# Does the KV cache type change decode speed on Vulkan?
# Same placement (cache 3584 + 8 pinned layers), same prompt, warm, 3 runs each.
param([string]$Cfg = 'cache+static8')
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$log = Join-Path $root 'results\raw\qwen\kv-ab.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
function Stop-Srv { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 3 }
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'

$extra = switch ($Cfg) {
    'cache+static8' { @('-ncmoe', '8', '--moe-cache-mib', '3584', '--moe-cache-cpu-share', '0') }
    'cpu'           { @('-ot', 'exps=CPU') }
    'static16'      { @('-ncmoe', '16') }
    default         { @('-ot', 'exps=CPU') }
}

foreach ($kv in @('q4_0', 'q8_0', 'f16')) {
    Stop-Srv
    $a = @('-m', $model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU',
        '--fit', 'off', '-fa', 'on', '-ctk', $kv, '-ctv', $kv, '-np', '1', '-t', '6',
        '-ub', '256', '-b', '1024', '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', '8192') + $extra
    $p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $root "results\raw\qwen\kv-$kv.log") `
        -RedirectStandardError (Join-Path $root "results\raw\qwen\kv-$kv.log.err")
    $ok = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 2
        if ($p.HasExited) { break }
        try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
    }
    if (-not $ok) { Note "== kv=$kv LOAD FAILED"; continue }
    $body = @{ prompt = 'Explain how a Kalman filter blends a gyroscope and an accelerometer.'; n_predict = 64; temperature = 0 } | ConvertTo-Json
    $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
    $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
    $vals = @()
    for ($r = 1; $r -le 3; $r++) {
        $res = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
        $vals += [double]$res.timings.predicted_per_second
    }
    Note ("== {0,-14} kv={1,-5} decode {2,6:N2} tok/s" -f $Cfg, $kv, (($vals | Measure-Object -Average).Average))
}
Stop-Srv
Note 'KV AB DONE'
