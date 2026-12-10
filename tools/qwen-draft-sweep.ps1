# Sweep the MTP draft context's ubatch at a fixed 250K window.
#
# The draft context is a real second llama_context (268+67 MiB KV, 405 MiB compute, 32 MiB
# h_nextn at 137,216 cells). Its compute buffer is sized from --spec-draft-n-ubatch, which
# defaults to --n-ubatch (256) even though a draft verification only needs n_draft+1 = 5 rows.
# Base config here is ncmoe 8 so the 250K window actually loads on a desktop that leaves ~9 GiB.
#
# Records a prefill probe as well: the draft context also ingests the prompt, so an undersized
# draft ubatch could cost prompt throughput even while it frees VRAM.

param(
    [int]$Ctx = 250000,
    [int]$Ncmoe = 8,
    [string]$Configs = 'dub256=;dub32=32;dub16=16;dub8=8',
    [string]$Out = 'results\raw\qwen\draft-sweep.log'
)

$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-IQ1S-norm208.gguf'
$log = Join-Path $root 'results\raw\qwen\draft-run.log'
$outPath = Join-Path $root $Out

function Get-ServerVram {
    $c = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue
    if (-not $c) { return 0 }
    $sum = $c.CounterSamples | Where-Object { $_.InstanceName -match 'pid_' } | ForEach-Object {
        $pr = Get-Process -Id ([int](($_.InstanceName -split '_')[1])) -ErrorAction SilentlyContinue
        if ($pr -and $pr.ProcessName -eq 'llama-server') { $_.CookedValue }
    } | Measure-Object -Sum
    return [int]($sum.Sum / 1MB)
}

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

# ~3k-token prompt to time draft-context prefill
$longPrompt = ((1..90) | ForEach-Object { "Section {0}. The Kalman filter maintains a state estimate and a covariance, predicts both through the motion model, then corrects them with the measurement. " -f $_ }) -join ''
$prefillBody = @{ prompt = $longPrompt; n_predict = 8; temperature = 0 } | ConvertTo-Json

foreach ($spec in $Configs.Split(';')) {
    $parts = $spec.Split('=')
    $name = $parts[0]
    $dub = if ($parts.Count -gt 1) { $parts[1].Trim() } else { '' }

    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 4

    # Host-visible memory must stay ENABLED for expert offload: disabling it measured 11.8 tok/s
    # against 81.7 at the same 9,452 MiB (results/raw/qwen/ncmoe-sweep.log).
    Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_NKVO_KEEP_GPU -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_QSA_GATHER -ErrorAction SilentlyContinue

    $a = @(
        '-m', $model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '--fit', 'off',
        '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0',
        '-np', '1', '-t', '8', '-ub', '256', '-b', '1024',
        '--no-warmup', '--min-p', '0.05', '--repeat-penalty', '1.05',
        '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx", '-n', '1024', '-v',
        '--spec-type', 'draft-mtp', '--spec-draft-n-max', '4', '-ctkd', 'q4_0', '-ctvd', 'q4_0'
    )
    if ($Ncmoe -gt 0) { $a += @('-ncmoe', "$Ncmoe") }
    if ($dub -ne '') { $a += @('--spec-draft-n-ubatch', $dub) }

    Remove-Item $log -ErrorAction SilentlyContinue
    $p = Start-Process $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"

    $ok = $false
    for ($i = 0; $i -lt 140; $i++) {
        Start-Sleep -Seconds 3
        if ($p.HasExited) { break }
        try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
    }

    $tag = "draft-ubatch=$name (ncmoe=$Ncmoe ctx=$Ctx)"
    if (-not $ok) {
        $err = (Get-Content "$log.err" -Tail 3 -ErrorAction SilentlyContinue) -join ' | '
        "FAIL  $tag  :: $err" | Out-File -FilePath $outPath -Append -Encoding utf8
        continue
    }

    $vram = Get-ServerVram

    $null = Invoke-RestMethod 'http://127.0.0.1:8099/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $codeBody -TimeoutSec 1800
    $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $proseBody -TimeoutSec 1800

    $pf = (Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $prefillBody -TimeoutSec 1800).timings

    $code = @()
    for ($i = 0; $i -lt 2; $i++) {
        $code += [math]::Round((Invoke-RestMethod 'http://127.0.0.1:8099/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $codeBody -TimeoutSec 1800).timings.predicted_per_second, 1)
    }
    $prose = @()
    for ($i = 0; $i -lt 2; $i++) {
        $prose += [math]::Round((Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $proseBody -TimeoutSec 1800).timings.predicted_per_second, 1)
    }

    $lines = Get-Content "$log.err" -ErrorAction SilentlyContinue | Select-String -Pattern 'buffer size =' |
        ForEach-Object { (($_.Line -replace '^.*?:\s+', '') -replace '\s+', ' ').Trim() } | Select-Object -First 14
    $devsum = 0.0
    foreach ($l in $lines) {
        if ($l -match '^Vulkan0' -and $l -match '([\d.]+) MiB') { $devsum += [double]$Matches[1] }
    }

    $row = @()
    $row += "=== $tag"
    $row += "  vram   : $vram MiB (driver counter)"
    $row += "  devsum : $('{0:N2}' -f $devsum) MiB (sum of Vulkan0 buffers from the log)"
    $row += "  prefill: $('{0:N0}' -f $pf.prompt_per_second) tok/s over $($pf.prompt_n) tokens"
    foreach ($l in $lines) { $row += "    $l" }
    $row += "  code   : $($code -join ', ') tok/s"
    $row += "  prose  : $($prose -join ', ') tok/s"
    $row | Out-File -FilePath $outPath -Append -Encoding utf8
    $row -join "`n"

    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 3
}
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
