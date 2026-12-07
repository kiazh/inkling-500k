# Fair A/B of expert placement on the 9/10 model, one harness, warm, repeated.
# Configs:
#   cpu            - all experts in CPU RAM (current default)
#   static16       - first 16 layers' experts pinned in VRAM, rest CPU
#   cache3584      - hot-expert GPU cache 3584 MiB, misses computed on GPU
#   cache+static8  - 8 layers pinned + cache for the rest
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$log = Join-Path $root 'results\raw\qwen\placement-ab.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
function Stop-Srv { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 3 }
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'

$configs = @(
    @{ name = 'cpu';           extra = @() },
    @{ name = 'static16';      extra = @('-ncmoe', '16') },
    @{ name = 'cache3584';     extra = @('--moe-cache-mib', '3584', '--moe-cache-cpu-share', '0') },
    @{ name = 'cache+static8'; extra = @('-ncmoe', '8', '--moe-cache-mib', '3584', '--moe-cache-cpu-share', '0') }
)

foreach ($c in $configs) {
    Stop-Srv
    $a = @('-m', $model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU',
        '--fit', 'off', '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-np', '1', '-t', '6',
        '-ub', '256', '-b', '1024', '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', '8192') + $c.extra
    # when a static split is used, experts are placed by -ncmoe; otherwise put them on CPU
    if (-not ($c.extra -contains '-ncmoe')) { $a += @('-ot', 'exps=CPU') }

    $p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $root "results\raw\qwen\ab-$($c.name).log") `
        -RedirectStandardError (Join-Path $root "results\raw\qwen\ab-$($c.name).log.err")
    $ok = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 2
        if ($p.HasExited) { break }
        try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
    }
    if (-not $ok) { Note "== $($c.name): LOAD FAILED"; continue }

    $body = @{ prompt = 'Explain how a Kalman filter blends a gyroscope and an accelerometer.'; n_predict = 64; temperature = 0 } | ConvertTo-Json
    $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
    $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
    $vals = @()
    for ($r = 1; $r -le 3; $r++) {
        $res = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
        $vals += [double]$res.timings.predicted_per_second
    }
    $avg = ($vals | Measure-Object -Average).Average
    Note ("== {0,-14} decode {1,6:N2} tok/s  (runs: {2})" -f $c.name, $avg, (($vals | ForEach-Object { [math]::Round($_, 2) }) -join ', '))
}
Stop-Srv
Note 'AB DONE'
