# window-gate.ps1 - one command that certifies which bandwidth state a cell ran in.
#
#   pwsh scripts/window-gate.ps1 -Tag ab-an `
#     -FlushBench rust-engine\target\release\ffn-r4-bench.exe `
#     -Command "cd rust-engine; .\target-serve\release\serve-500k.exe ..\models\inkling-ptqAn.gguf --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c7 --ctx 131072 --decode 32"
#
# Why: the same binary measured 66 and 95 ms within an hour (1.44x). The rate ladder on
# this box is 315.5 / 200.4 / 141.7 GB/s = MCLK 1000 / 673 / 456 MHz, and 1000/673 = 1.49.
# A cell without its state is a cell without its units.
#
# The primary probe is the 160 MiB store flush ("clock warm"), a kernel, not a sensor:
#   >=250 GB/s = FAST (state 2-3), 180-250 = STATE2, 120-180 = STATE1, <120 = LOW.
# The ADL mem_clk is recorded as a secondary number only. On this box it read 182-184 MHz
# at both idle and 99% / 137 W load on 2026-12-04 (results/raw/window/adl-live-10s.txt),
# so it does not map 1:1 to the 456/673/1000 DPM table and is not thresholded here.
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Command,
    [string]$FlushBench = '',
    [int]$FlushSeries = 1000,
    [double]$Interval = 1.0,
    [int]$MaxMinutes = 240
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$outDir = Join-Path $root 'results\raw\window'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$clkPath = Join-Path $outDir "$Tag-memclk.txt"
$runPath = Join-Path $outDir "$Tag-run.log"
$verdictPath = Join-Path $outDir "$Tag-verdict.json"

$py = Join-Path $root '.venv-scraper\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = 'python' }
$adl = Join-Path $root 'tools\adl-clock.py'
$samples = [int]($MaxMinutes * 60 / $Interval)

function Get-FlushRate([string]$text) {
    $rates = @()
    foreach ($line in ($text -split "`n")) {
        if ($line -match 'clock warm:.*\((\d+(?:\.\d+)?) GB/s sustained\)') {
            $rates += [double]$Matches[1]
        }
    }
    if ($rates.Count) { return ($rates | Measure-Object -Maximum).Maximum }
    return $null
}

# 1. optional pre-flight flush (its own 1.5 s warm-up is the probe)
$preFlush = $null
if ($FlushBench -ne '') {
    $bench = if ([IO.Path]::IsPathRooted($FlushBench)) { $FlushBench } else { Join-Path $root $FlushBench }
    Push-Location (Join-Path $root 'rust-engine')
    $pre = & $bench --wall --series $FlushSeries 2>&1 | Out-String
    Pop-Location
    $pre | Set-Content (Join-Path $outDir "$Tag-flush-pre.txt")
    $preFlush = Get-FlushRate $pre
}

# 2. clock sampler for the whole cell
$job = Start-Job -ScriptBlock {
    param($py, $adl, $samples, $interval, $out)
    & $py -u $adl $samples $interval *> $out
} -ArgumentList $py, $adl, $samples, $Interval, $clkPath
Start-Sleep -Milliseconds 800

# 3. the cell
$sw = [Diagnostics.Stopwatch]::StartNew()
try {
    & pwsh -NoProfile -Command $Command *> $runPath
    $code = $LASTEXITCODE
} catch {
    $_ | Out-String | Set-Content $runPath
    $code = 1
}
$elapsedMs = [math]::Round($sw.Elapsed.TotalMilliseconds)
Stop-Job $job -ErrorAction SilentlyContinue
Remove-Job $job -Force -ErrorAction SilentlyContinue

# 4. optional post-flight flush
$postFlush = $null
if ($FlushBench -ne '') {
    $bench = if ([IO.Path]::IsPathRooted($FlushBench)) { $FlushBench } else { Join-Path $root $FlushBench }
    Push-Location (Join-Path $root 'rust-engine')
    $post = & $bench --wall --series $FlushSeries 2>&1 | Out-String
    Pop-Location
    $post | Set-Content (Join-Path $outDir "$Tag-flush-post.txt")
    $postFlush = Get-FlushRate $post
}

# 5. state: the best flush seen (pre, in-run, post); the slow state is the one that matters
$runText = if (Test-Path $runPath) { Get-Content $runPath -Raw } else { '' }
$inRun = Get-FlushRate $runText
$rates = @($preFlush, $inRun, $postFlush) | Where-Object { $_ -ne $null }
$flush = if ($rates.Count) { ($rates | Measure-Object -Minimum).Minimum } else { $null }
$state = if ($flush -eq $null) { 'NO-FLUSH' }
         elseif ($flush -ge 250) { 'FAST' }
         elseif ($flush -ge 180) { 'STATE2' }
         elseif ($flush -ge 120) { 'STATE1' }
         else { 'LOW' }
$verdict = if ($state -eq 'FAST') { 'ADMISSIBLE' } else { 'NOT-ADMISSIBLE' }
$note = switch ($state) {
    'FAST' { 'same-state A/B allowed; still interleave control/candidate/control' }
    'STATE2' { '~1.5x slower than FAST: quote the state, do not compare with a FAST cell' }
    'STATE1' { '~2.2x slower than FAST: kill and fix the clock (docs/rate-limit-windows.md S4.3)' }
    'LOW' { 'below state 1: thermal/power or a co-tenant; discard' }
    default { 'no clock-warm line: run with -FlushBench or use a binary that prints it' }
}

$vals = @()
if (Test-Path $clkPath) {
    Get-Content $clkPath | ForEach-Object {
        if ($_ -match 'mem_clk=(\d+)') { $v = [int]$Matches[1]; if ($v -gt 0) { $vals += $v } }
    }
}
$sorted = @($vals | Sort-Object)
$med = if ($sorted.Count) { $sorted[[int]($sorted.Count / 2)] } else { 0 }

$result = [pscustomobject]@{
    tag                = $Tag
    state              = $state
    verdict            = $verdict
    flush_gbs_min      = $flush
    flush_pre_gbs      = $preFlush
    flush_inrun_gbs    = $inRun
    flush_post_gbs     = $postFlush
    mem_clk_median_mhz = $med
    mem_clk_note       = 'secondary only; 182-184 MHz seen at idle and at 99%/137 W, not a validated DPM read'
    samples            = $sorted.Count
    elapsed_ms         = $elapsedMs
    exit_code          = $code
    note               = $note
    clock_log          = $clkPath
    run_log            = $runPath
}
$result | ConvertTo-Json -Compress | Tee-Object $verdictPath
if ($state -ne 'FAST' -or $code -ne 0) { exit 2 }
