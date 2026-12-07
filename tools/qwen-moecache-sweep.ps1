# Test the MoE hot-expert cache knobs on the 9/10 model.
# --moe-cache-mib     : GPU cache for experts that nominally live in CPU RAM
# --moe-cache-cpu-share: fraction of cache misses computed on the host (0 = copy to GPU)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$log = Join-Path $root 'results\raw\qwen\moecache-sweep.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
function Stop-Srv { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 3 }
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'

$configs = @(
    @{ name = 'cache0';        cache = $null; share = $null },
    @{ name = 'cache3584_s0';  cache = '3584'; share = '0' },
    @{ name = 'cache3584_s1';  cache = '3584'; share = '1' },
    @{ name = 'cache6144_s0';  cache = '6144'; share = '0' }
)

foreach ($c in $configs) {
    Stop-Srv
    $a = @('-m', $model, '-ngl', '99', '-ot', 'exps=CPU', '-ot', 'per_layer_token_embd=CPU',
        '--fit', 'off', '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-np', '1', '-t', '6',
        '-ub', '256', '-b', '1024', '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', '8192')
    if ($c.cache) { $a += @('--moe-cache-mib', $c.cache) }
    if ($c.share) { $a += @('--moe-cache-cpu-share', $c.share) }

    $p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $root "results\raw\qwen\mc-$($c.name).log") `
        -RedirectStandardError (Join-Path $root "results\raw\qwen\mc-$($c.name).log.err")
    $ok = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 2
        if ($p.HasExited) { break }
        try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
    }
    if (-not $ok) {
        Note "== $($c.name): LOAD FAILED"
        Get-Content (Join-Path $root "results\raw\qwen\mc-$($c.name).log.err") -Tail 6 | ForEach-Object { Note "   | $_" }
        continue
    }
    # warm once, then measure
    $body = @{ prompt = 'Explain how a Kalman filter works.'; n_predict = 64; temperature = 0 } | ConvertTo-Json
    $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
    $r = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
    Note ("== {0}: decode={1:N2} tok/s  prefill={2:N2} tok/s" -f $c.name, $r.timings.predicted_per_second, $r.timings.prompt_per_second)
}
Stop-Srv
Note 'SWEEP DONE'
