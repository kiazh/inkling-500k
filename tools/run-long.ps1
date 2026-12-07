# Long-context run for the q1_0 model, with a wedge watchdog.
#
# Every parameter is a simple value so this can be launched with `pwsh -File`
# without the quoting problems that broke the generic guarded runner.
#
# Wedge signature (measured twice before): process alive, CPU time and output size
# both frozen, GPU pinned. Killing at 75 s beats waiting 16 minutes.
param(
    [int]$P = 32768,
    [int]$N = 32,
    [int]$D = 0,
    [string]$Tag = 'long',
    [string]$Model = 'C:\Users\kiash\inkling-500k\models\qwen4\Qwen4-35B-A3B-q1-0exp.gguf',
    [int]$Ub = 256,
    [int]$Batch = 1024,
    [string]$CtK = 'q4_0',
    [string]$CtV = 'q4_0',
    [int]$Threads = 6,
    [int]$StallSeconds = 75,
    [int]$MaxMinutes = 60
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$bench = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-bench.exe'
$outFile = Join-Path $root "results\raw\qwen\long-$Tag.txt"
$log = Join-Path $root 'results\raw\qwen\long.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

Get-Process llama-bench,llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'

$args = @('-m', $Model, '-p', "$P", '-n', "$N", '-r', '1', '-ngl', '99',
    '-ot', 'per_layer_token_embd=CPU', '-fa', 'on',
    '-ctk', $CtK, '-ctv', $CtV, '-t', "$Threads", '-ub', "$Ub", '-b', "$Batch", '-o', 'json')
if ($D -gt 0) { $args += @('-d', "$D") }

Note "START $Tag  p=$P n=$N d=$D ub=$Ub b=$Batch kv=${CtK}/${CtV}"
Note ("args: " + ($args -join ' '))
$sw = [Diagnostics.Stopwatch]::StartNew()
$proc = Start-Process -FilePath $bench -ArgumentList $args -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $outFile -RedirectStandardError "$outFile.err"

$lastCpu = 0.0; $lastSize = 0; $stallSince = Get-Date; $wedge = $false
while (-not $proc.HasExited) {
    Start-Sleep -Seconds 5
    if ($proc.HasExited) { break }
    $proc.Refresh()
    $cpu = $proc.CPU
    $size = if (Test-Path $outFile) { (Get-Item $outFile).Length } else { 0 }
    if (($cpu - $lastCpu) -gt 0.4 -or $size -ne $lastSize) {
        $lastCpu = $cpu; $lastSize = $size; $stallSince = Get-Date
    } elseif (((Get-Date) - $stallSince).TotalSeconds -ge $StallSeconds) {
        Note "WEDGE: frozen $StallSeconds s (cpu=$([math]::Round($cpu,1))s out=$size B) - kill"
        try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
        $wedge = $true; break
    }
    if ($sw.Elapsed.TotalMinutes -gt $MaxMinutes) {
        Note "TIMEOUT ${MaxMinutes}m - kill"; try { Stop-Process -Id $proc.Id -Force } catch {}
        $wedge = $true; break
    }
}
$sw.Stop()
Note "exit after $([math]::Round($sw.Elapsed.TotalMinutes,1)) min wedge=$wedge"

if ($wedge) { Note "RESULT $Tag WEDGE"; exit 3 }
$raw = if (Test-Path $outFile) { Get-Content $outFile -Raw } else { '' }
$i = $raw.IndexOf('[')
if ($i -lt 0) { Note 'no json'; ($raw -split "`n" | Select-Object -Last 6) | ForEach-Object { Note "  | $_" }; exit 2 }
try {
    $rows = $raw.Substring($i) | ConvertFrom-Json
    foreach ($r in $rows) {
        Note ("RESULT $Tag p=$($r.n_prompt) n=$($r.n_gen) $([math]::Round($r.avg_ts,2)) tok/s")
    }
} catch { Note "parse fail: $_"; exit 2 }
Note "DONE $Tag"
