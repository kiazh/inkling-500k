# Sweep the Vulkan env knobs that plausibly attack the two measured overhead terms:
#   ~13 ms/token of per-token dispatch (the tree logs ~984 MUL_MAT_ID launches per token)
#   ~18 ms/token of QSA indexer chain at a 262144 window
#
# Each arm: same model, same prompt, warm, 3 runs, report decode tok/s.
# These are env vars, not code changes - if none of them move the needle, the remaining
# gap genuinely needs an engine patch and should be reported as such.
param(
    [int]$Ctx = 262144,
    [int]$N = 64,
    [string]$Tag = 'vkenv',
    [string]$Model = 'C:\Users\kiash\inkling-500k\models\qwen4\iq1s\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$log = Join-Path $root "results\raw\qwen\$Tag.log"
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
function Stop-Srv { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 3 }

$arms = @(
    @{ name = 'baseline';            env = @{} },
    @{ name = 'nodes64';             env = @{ GGML_VK_MAX_NODES_PER_SUBMIT = '64' } },
    @{ name = 'nodes256';            env = @{ GGML_VK_MAX_NODES_PER_SUBMIT = '256' } },
    @{ name = 'force_mmvq';          env = @{ GGML_VK_FORCE_MMVQ = '1' } },
    @{ name = 'disable_mmvq';        env = @{ GGML_VK_DISABLE_MMVQ = '1' } },
    @{ name = 'no_async';            env = @{ GGML_VK_DISABLE_ASYNC = '1' } },
    @{ name = 'suballoc64';          env = @{ GGML_VK_SUBALLOCATION_BLOCK_SIZE = '67108864' } }
)

foreach ($arm in $arms) {
    Stop-Srv
    # reset the knobs we care about, then apply this arm
    foreach ($k in 'GGML_VK_MAX_NODES_PER_SUBMIT', 'GGML_VK_FORCE_MMVQ', 'GGML_VK_DISABLE_MMVQ', 'GGML_VK_DISABLE_ASYNC', 'GGML_VK_SUBALLOCATION_BLOCK_SIZE') {
        Remove-Item "Env:$k" -ErrorAction SilentlyContinue
    }
    $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM = '1'
    foreach ($k in $arm.env.Keys) { Set-Item -Path "Env:$k" -Value $arm.env[$k] }

    $a = @('-m', $Model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '--fit', 'off',
        '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-np', '1', '-t', '6',
        '-ub', '256', '-b', '1024', '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx")
    $p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $root "results\raw\qwen\env-$($arm.name).log") `
        -RedirectStandardError (Join-Path $root "results\raw\qwen\env-$($arm.name).log.err")
    $ok = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 2
        if ($p.HasExited) { break }
        try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
    }
    if (-not $ok) { Note "== $($arm.name): LOAD FAILED"; continue }

    $body = @{ prompt = 'Explain how a Kalman filter blends a gyroscope and an accelerometer.'; n_predict = $N; temperature = 0; cache_prompt = $false } | ConvertTo-Json
    $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
    $vals = @()
    for ($r = 1; $r -le 3; $r++) {
        $res = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
        $vals += [double]$res.timings.predicted_per_second
    }
    Note ("== {0,-14} decode {1,6:N2} tok/s  ({2})" -f $arm.name, (($vals | Measure-Object -Average).Average), (($vals | ForEach-Object { [math]::Round($_, 1) }) -join ', '))
}
Stop-Srv
Note 'VKENV SWEEP DONE'
