# Guarded llama-bench: kill a run that wedges the GPU instead of waiting 16 minutes.
#
# A wedge looks like: process alive, but CPU time and output size both frozen.
# (Measured 2026-12-07 11:39: process blocked in a driver call with 7.7 s CPU
#  accumulated over 16 minutes and the GPU pinned at 80%.)
#
# On detection: kill, record a 'wedge' row to results/raw/qwen/guarded.jsonl,
# and exit non-zero so the caller can stop rather than pile more runs onto a dead device.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [string[]]$BenchArgs,
    # Space-separated alternative to -BenchArgs; survives being passed through `pwsh -File`
    # without the quoting mangling that turns each element into a literal "'-m'".
    [string]$ArgString = '',
    [int]$StallSeconds = 90,
    [int]$MaxMinutes = 90
)
$ErrorActionPreference = 'Continue'
if ($ArgString -ne '') { $BenchArgs = $ArgString -split '\s+' | Where-Object { $_ -ne '' } }
if (-not $BenchArgs) { Write-Host 'no args'; exit 1 }
$root = 'C:\Users\kiash\inkling-500k'
$bin = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-bench.exe'
$outFile = Join-Path $root "results\raw\qwen\guarded-$Tag.txt"
$jsonl = Join-Path $root 'results\raw\qwen\guarded.jsonl'
$log = Join-Path $root 'results\raw\qwen\guarded.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
function Row($o) { ($o | ConvertTo-Json -Compress) | Out-File $jsonl -Append -Encoding utf8 }

Get-Process llama-bench,llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'

Note "START $Tag : $($BenchArgs -join ' ')"
$p = Start-Process -FilePath $bin -ArgumentList $BenchArgs -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $outFile -RedirectStandardError "$outFile.err"

$lastCpu = 0.0; $lastSize = 0; $stallSince = Get-Date; $sw = [Diagnostics.Stopwatch]::StartNew()
$wedge = $false
while (-not $p.HasExited) {
    Start-Sleep -Seconds 5
    if ($p.HasExited) { break }
    $p.Refresh()
    $cpu = $p.CPU
    $size = if (Test-Path $outFile) { (Get-Item $outFile).Length } else { 0 }
    if (($cpu - $lastCpu) -gt 0.4 -or $size -ne $lastSize) {
        $lastCpu = $cpu; $lastSize = $size; $stallSince = Get-Date
    } elseif (((Get-Date) - $stallSince).TotalSeconds -ge $StallSeconds) {
        Note "WEDGE: no cpu/IO progress for $StallSeconds s (cpu=$([math]::Round($cpu,1))s, out=$size B) - killing"
        try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
        $wedge = $true
        break
    }
    if ($sw.Elapsed.TotalMinutes -gt $MaxMinutes) {
        Note "TIMEOUT after $MaxMinutes min - killing"
        try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
        $wedge = $true
        break
    }
}
$sw.Stop()
Start-Sleep -Seconds 1

if ($wedge) {
    Row @{ tag = $Tag; ok = $false; wedge = $true; seconds = [math]::Round($sw.Elapsed.TotalSeconds,1) }
    Note "RESULT $Tag : WEDGE after $([math]::Round($sw.Elapsed.TotalSeconds,1)) s"
    exit 3
}

$raw = if (Test-Path $outFile) { Get-Content $outFile -Raw } else { '' }
$i = $raw.IndexOf('[')
if ($i -lt 0) {
    Note "no json; tail:"
    ($raw -split "`n" | Select-Object -Last 5) | ForEach-Object { Note "  | $_" }
    Row @{ tag = $Tag; ok = $false; wedge = $false; error = 'no-json' }
    exit 2
}
try {
    $rows = $raw.Substring($i) | ConvertFrom-Json
    $recs = @()
    foreach ($r in $rows) {
        $recs += [pscustomobject]@{ n_prompt = $r.n_prompt; n_gen = $r.n_gen; tps = [math]::Round($r.avg_ts, 2) }
        Note ("  p=$($r.n_prompt) n=$($r.n_gen)  $([math]::Round($r.avg_ts,2)) tok/s")
    }
    Row @{ tag = $Tag; ok = $true; wedge = $false; seconds = [math]::Round($sw.Elapsed.TotalSeconds,1); rows = $recs }
} catch {
    Note "parse fail: $_"
    Row @{ tag = $Tag; ok = $false; wedge = $false; error = 'parse' }
    exit 2
}
Note "DONE $Tag"
exit 0
