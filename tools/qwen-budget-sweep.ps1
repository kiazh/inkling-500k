# Spend non-expert VRAM savings on keeping experts resident.
#
# At 250K a layer of offloaded experts costs ~135 MiB and ~2.5 tok/s of code throughput, so any
# MiB recovered from a non-expert term can be traded back for speed. The terms available, all
# measured on this box:
#
#   MTP draft compute buffer   405 MiB   sized from --spec-draft-n-ubatch (default = --n-ubatch)
#   token_embd on the GPU      273 MiB   -ot token_embd=CPU (already used in the low-VRAM profile)
#   main compute buffer        475 MiB   scales with -ub
#
# Each config is measured for VRAM, code tok/s, prose tok/s and code-gate output, so the trade is
# recorded as data rather than inferred.

param(
    [int]$Ctx = 250000,
    [string]$Out = 'results\raw\qwen\budget-sweep.log'
)

$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-IQ1S-norm208.gguf'
$log = Join-Path $root 'results\raw\qwen\budget-run.log'
$outPath = Join-Path $root $Out

$configs = @(
    # Per-expert residency with pinned host experts and a CPU share of every layer's misses. This is
    # the only flags-only architecture that keeps the GPU busy while the CPU works, and it needs far
    # less VRAM than whole-layer offload because the GPU cache holds only hot experts.
    @{ name = 'C_cpumoe_pinned_share'; ncmoe = 0; extra = @('--cpu-moe', '--moe-cache-mib', '3000', '--moe-cache-cpu-share', '0.25', '-lm', 'none', '-ub', '256') }
)

$codeText = @'
def merge(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    out.extend(a[i:]); out.extend(b[j:])
    return out
'@
$codeAsk = "Here is my code:`n$codeText`nAdd type hints and a docstring, keeping the implementation identical. Return the full function."

$codeBody = @{
    messages = @(@{ role = 'user'; content = $codeAsk })
    n_predict = 400
    temperature = 0.2
    chat_template_kwargs = @{ enable_thinking = $false; reasoning_effort = 'off' }
} | ConvertTo-Json -Depth 6

$proseBody = @{
    prompt = 'Explain how a Kalman filter works.'
    n_predict = 300
    temperature = 0.8
    min_p = 0.05
    repeat_penalty = 1.05
} | ConvertTo-Json

foreach ($cfg in $configs) {
    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 4

    Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM -ErrorAction SilentlyContinue
    Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_NKVO_KEEP_GPU -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_QSA_GATHER -ErrorAction SilentlyContinue
    if ($cfg.env) { foreach ($k in $cfg.env.Keys) { Set-Item -Path "Env:$k" -Value $cfg.env[$k] } }

    $a = @(
        '-m', $model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '--fit', 'off',
        '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0',
        '-np', '1', '-t', '8', '-b', '1024',
        '--no-warmup', '--min-p', '0.05', '--repeat-penalty', '1.05',
        '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx", '-n', '1024', '-v',
        '--spec-type', 'draft-mtp', '--spec-draft-n-max', '4', '-ctkd', 'q4_0', '-ctvd', 'q4_0'
    )
    if ($cfg.ncmoe -gt 0) { $a += @('-ncmoe', "$($cfg.ncmoe)") }
    $a += $cfg.extra

    Remove-Item $log -ErrorAction SilentlyContinue
    $p = Start-Process $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"

    $ok = $false
    for ($i = 0; $i -lt 150; $i++) {
        Start-Sleep -Seconds 3
        if ($p.HasExited) { break }
        try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
    }
    if (-not $ok) {
        $err = (Get-Content "$log.err" -Tail 3 -ErrorAction SilentlyContinue) -join ' | '
        "FAIL  $($cfg.name)  :: $err" | Out-File -FilePath $outPath -Append -Encoding utf8
        continue
    }

    $c = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue
    $vram = [int](($c.CounterSamples | Where-Object { $_.InstanceName -match 'pid_' } | ForEach-Object {
        $pr = Get-Process -Id ([int](($_.InstanceName -split '_')[1])) -ErrorAction SilentlyContinue
        if ($pr -and $pr.ProcessName -eq 'llama-server') { $_.CookedValue }
    } | Measure-Object -Sum).Sum / 1MB)

    $null = Invoke-RestMethod 'http://127.0.0.1:8099/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $codeBody -TimeoutSec 1800
    $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $proseBody -TimeoutSec 1800

    $code = @()
    for ($i = 0; $i -lt 2; $i++) {
        $code += [math]::Round((Invoke-RestMethod 'http://127.0.0.1:8099/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $codeBody -TimeoutSec 1800).timings.predicted_per_second, 1)
    }
    $prose = @()
    for ($i = 0; $i -lt 2; $i++) {
        $prose += [math]::Round((Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $proseBody -TimeoutSec 1800).timings.predicted_per_second, 1)
    }

    $lines = Get-Content "$log.err" -ErrorAction SilentlyContinue | Select-String -Pattern 'buffer size =' |
        ForEach-Object { (($_.Line -replace '^.*?:\s+', '') -replace '\s+', ' ').Trim() } | Select-Object -First 16
    $devsum = 0.0
    foreach ($l in $lines) { if ($l -match '^Vulkan0' -and $l -match '([\d.]+) MiB') { $devsum += [double]$Matches[1] } }

    $row = @()
    $row += "=== $($cfg.name)  (ncmoe=$($cfg.ncmoe))"
    $row += "  vram   : $vram MiB (driver counter)   devsum $('{0:N2}' -f $devsum) MiB"
    foreach ($l in $lines) { $row += "    $l" }
    $row += "  code   : $($code -join ', ') tok/s"
    $row += "  prose  : $($prose -join ', ') tok/s"
    $row | Out-File -FilePath $outPath -Append -Encoding utf8
    $row -join "`n"

    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 3
}
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
