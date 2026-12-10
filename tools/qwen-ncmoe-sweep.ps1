# Sweep partial MoE offload (-ncmoe) at a fixed window with GPU-resident KV + MTP.
#
# Why this exists: with the desktop alive the card offers ~9.07 GiB, but 250K with GPU KV,
# MTP d4 and q4_0 KV needs ~9.9 GiB by llama.cpp's own buffer accounting. The only component
# that can leave VRAM without moving KV to host (which costs the speed we want) is the expert
# weights. -ncmoe N keeps the MoE weights of the first N layers in host RAM and leaves
# everything else - attention, KV, recurrent state, the MTP draft - on the GPU.
#
# Records, per config: VRAM by the driver counter, the buffer decomposition from the log, and
# decode tok/s on a code task and on prose. Appends each row as soon as it is measured so a
# timeout cannot lose earlier results.
#
#   pwsh -File tools\qwen-ncmoe-sweep.ps1 -Ctx 250000

param(
    [int]$Ctx = 250000,
    # comma-separated on the CLI, split here: a [int[]] parameter binds "8,10,12" as 81012
    [string]$NcmoeList = '8,10,12',
    [int]$DraftMax = 4,
    [string]$Spec = 'draft-mtp',
    [switch]$NoHostVisible,
    [string]$Out = 'results\raw\qwen\ncmoe-sweep.log'
)

$Ncmoe = $NcmoeList.Split(',') | ForEach-Object { [int]$_.Trim() }
foreach ($n in $Ncmoe) { if ($n -lt 0 -or $n -gt 4000) { throw "ncmoe $n out of range; 81012 means the comma list was parsed as one number" } }

$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-IQ1S-norm208.gguf'
$log = Join-Path $root 'results\raw\qwen\ncmoe-run.log'
$outPath = Join-Path $root $Out

if (-not (Test-Path $srv)) { throw "missing $srv" }
if (-not (Test-Path $model)) { throw "missing $model" }

function Get-ServerVram {
    $c = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue
    if (-not $c) { return 0 }
    $sum = $c.CounterSamples | Where-Object { $_.InstanceName -match 'pid_' } | ForEach-Object {
        $pr = Get-Process -Id ([int](($_.InstanceName -split '_')[1])) -ErrorAction SilentlyContinue
        if ($pr -and $pr.ProcessName -eq 'llama-server') { $_.CookedValue }
    } | Measure-Object -Sum
    return [int]($sum.Sum / 1MB)
}

function Invoke-Completion([string]$body) {
    $r = Invoke-RestMethod "http://127.0.0.1:8099/v1/chat/completions" -Method Post `
        -ContentType 'application/json' -Body $body -TimeoutSec 1800
    return $r
}

$codeAsk = @'
Here is my code:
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
Add type hints and a docstring, keeping the implementation identical. Return the full function.
'@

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

foreach ($n in $Ncmoe) {
    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 4

    if ($NoHostVisible) {
        $env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'
    } else {
        Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM -ErrorAction SilentlyContinue
    }
    Remove-Item Env:LLAMA_NKVO_KEEP_GPU -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_QSA_GATHER -ErrorAction SilentlyContinue

    $a = @(
        '-m', $model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '--fit', 'off',
        '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0',
        '-np', '1', '-t', '8', '-ub', '256', '-b', '1024',
        '--no-warmup', '--min-p', '0.05', '--repeat-penalty', '1.05',
        '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx", '-n', '1024', '-v'
    )
    if ($n -gt 0) { $a += @('-ncmoe', "$n") }
    if ($Spec -ne 'none') {
        $a += @('--spec-type', $Spec, '--spec-draft-n-max', "$DraftMax", '-ctkd', 'q4_0', '-ctvd', 'q4_0')
    }

    Remove-Item $log -ErrorAction SilentlyContinue
    $p = Start-Process $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"

    $ok = $false
    for ($i = 0; $i -lt 140; $i++) {
        Start-Sleep -Seconds 3
        if ($p.HasExited) { break }
        try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
    }

    $tag = "ncmoe=$n spec=$Spec/$DraftMax hv=$(-not $NoHostVisible)"
    if (-not $ok) {
        $err = (Get-Content "$log.err" -Tail 3 -ErrorAction SilentlyContinue) -join ' | '
        "FAIL  $tag  :: $err" | Out-File -FilePath $outPath -Append -Encoding utf8
        continue
    }

    $props = Invoke-RestMethod 'http://127.0.0.1:8099/props' -TimeoutSec 20
    $nctx = $props.default_generation_settings.n_ctx
    $vram = Get-ServerVram

    # one warm-up on each workload, then two measured runs each
    $null = Invoke-Completion $codeBody
    $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $proseBody -TimeoutSec 1800

    $code = @()
    for ($i = 0; $i -lt 2; $i++) { $code += [math]::Round((Invoke-Completion $codeBody).timings.predicted_per_second, 1) }
    $prose = @()
    for ($i = 0; $i -lt 2; $i++) {
        $r = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $proseBody -TimeoutSec 1800
        $prose += [math]::Round($r.timings.predicted_per_second, 1)
    }

    $lines = Get-Content "$log.err" -ErrorAction SilentlyContinue | Select-String -Pattern 'buffer size =' |
        ForEach-Object { ($_.Line -replace '^\S+\s+\S+\s+\S+\s+', '').Trim() } | Select-Object -First 12
    $sum = 0
    foreach ($l in $lines) { if ($l -match '([\d.]+) MiB' -and $l -notmatch 'CPU_Mapped') { $sum += [double]$Matches[1] } }

    $row = @()
    $row += "=== $tag"
    $row += "  n_ctx  : $nctx"
    $row += "  vram   : $vram MiB (driver counter)"
    $row += "  buffers: $('{0:N2}' -f $sum) MiB on Vulkan0 (sum of logged device buffers)"
    foreach ($l in $lines) { $row += "    $l" }
    $row += "  code   : $($code -join ', ') tok/s"
    $row += "  prose  : $($prose -join ', ') tok/s"
    $row | Out-File -FilePath $outPath -Append -Encoding utf8
    $row -join "`n"

    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 3
}
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
