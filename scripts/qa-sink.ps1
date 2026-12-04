# qa-sink: SealKV per-key precision map gate (one GPU job, locked).
#
# 1. 128-token prefill of the 500K prompt prefix with INKLING_SINKROWS=128 ->
#    exact f16-source K/V for positions 0..127 at the four global slots.
# 2. build sink-l{5,11,17,23}-p{P}.bin
# 3. 16K gate: q16d3, temp 0, decode 320, sink off vs on.
# 4. 500K gate: srv30, 16K fixture, temp 0, decode 320, sink off vs on.
#
# Gate stated before the numbers: 500K >=8/10 (from 6) OR 16K +1 with no other
# change, and the 500K score not worse.
param(
    [int]$P = 128,
    [switch]$Skip500k,
    [switch]$Skip16k,
    [switch]$NoPrefill
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\quality-sink'
$Exe = Join-Path $Root 'rust-engine\target\release\sink-serve.exe'
$Pre = Join-Path $Root 'rust-engine\target\release\prefill-chain.exe'
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs16 = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Fix16 = Join-Path $Root 'fixtures\qa-gt16k.json'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Log = Join-Path $Raw 'qa-sink-driver.log'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function FreeMB { [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1KB) }
function Wait-Ram([int]$need) {
    for ($i = 0; $i -lt 120; $i++) {
        if ((FreeMB) -ge $need) { return }
        Log "wait ram: $(FreeMB) MB < $need"
        Start-Sleep -Seconds 5
    }
    throw "not enough free RAM ($(FreeMB) MB < $need MB)"
}

$owner = 'quality-sink'
$locked = $false
try {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire $owner "qa-sink P=$P" | Tee-Object -Variable acq
    if ($LASTEXITCODE -eq 3) { Log "BUSY: $acq"; exit 3 }
    $locked = $true
    $refSha = if (Test-Path $Exe) { (Get-FileHash $Exe -Algorithm SHA256).Hash } else { 'missing' }
    Log "binary sha256 $refSha"
    Log "free MB $((FreeMB))"

    if (-not $NoPrefill) {
        Wait-Ram 4000
        $env:INKLING_VISDUMP = (Join-Path $Raw 'sink128')
        $env:INKLING_SINKROWS = "$P"
        $t = Get-Date
        $pargv = @($Model, '--ids', (Join-Path $Root 'fixtures\prompt-500k.ids'),
            '--chunk', '16384', '--ctx', '16384', '--layers', '24', '--visits48', '--max-keys', '32768',
            '--ckpt-tag', 'sink16k', '--no-validate')
        $proc = Start-Process -FilePath $Pre -WorkingDirectory (Join-Path $Root 'rust-engine') -ArgumentList $pargv `
            -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput (Join-Path $Raw 'sink128.out') `
            -RedirectStandardError (Join-Path $Raw 'sink128.err')
        Remove-Item Env:INKLING_VISDUMP, Env:INKLING_SINKROWS -ErrorAction SilentlyContinue
        Log "sink128 prefill exit $($proc.ExitCode) in $([math]::Round(((Get-Date)-$t).TotalSeconds,1))s"
        if ($proc.ExitCode -ne 0) { throw "sink128 prefill failed" }
        & (Join-Path $Root '.venv-scraper\Scripts\python.exe') (Join-Path $Root 'scripts\build_sink_from_prefill.py') | Tee-Object -FilePath (Join-Path $Raw 'build_sidecar.txt')
        if ($LASTEXITCODE -ne 0) { throw "sidecar build failed" }
    }

    function Run-Qa([string]$name, [string]$tag, [int]$ctx, [string]$questions, [int]$decode, [bool]$sink) {
        Wait-Ram 4000
        $out = Join-Path $Raw "$name.md"
        $so = Join-Path $Raw "$name.out"
        $se = Join-Path $Raw "$name.err"
        $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', $tag, '--ctx', "$ctx",
            '--plan', $Plan, '--questions', $questions, '--decode', "$decode",
            '--think-budget', '32', '--temp', '0', '--top-p', '1.0', '--effort', 'high',
            '--seed', '11400714819323198485', '--skip-fast-check', '--out', $out)
        if ($sink) {
            $env:INKLING_SINK = '1'
            $env:INKLING_SINK_DIR = $Raw
            $env:INKLING_SINK_P = "$P"
        } else {
            Remove-Item Env:INKLING_SINK, Env:INKLING_SINK_DIR, Env:INKLING_SINK_P -ErrorAction SilentlyContinue
        }
        $t = Get-Date
        $proc = Start-Process -FilePath $Exe -WorkingDirectory (Join-Path $Root 'rust-engine') -ArgumentList $argv `
            -NoNewWindow -Wait -PassThru -RedirectStandardOutput $so -RedirectStandardError $se
        Remove-Item Env:INKLING_SINK, Env:INKLING_SINK_DIR, Env:INKLING_SINK_P -ErrorAction SilentlyContinue
        $sec = [math]::Round(((Get-Date)-$t).TotalSeconds, 1)
        Log "run $name exit $($proc.ExitCode) ${sec}s"
        $score = & (Join-Path $Root '.venv-scraper\Scripts\python.exe') (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture $Fix16 --transcript $out 2>&1
        $score | Set-Content (Join-Path $Raw "$name.score.txt")
        $line = ($score | Select-String 'score:').Line
        Log "$name | $line"
        return [int]([regex]::Match($line, '(\d+)/10').Groups[1].Value)
    }

    $res = @{}
    if (-not $Skip16k) {
        $res['16k_off'] = Run-Qa '16k-off' 'q16d3' 16384 $Qs16 320 $false
        $res['16k_sink'] = Run-Qa '16k-sink' 'q16d3' 16384 $Qs16 320 $true
    }
    if (-not $Skip500k) {
        $res['500k_off'] = Run-Qa '500k-off' 'srv30' 499995 $Qs16 320 $false
        $res['500k_sink'] = Run-Qa '500k-sink' 'srv30' 499995 $Qs16 320 $true
    }
    Log ("RESULT " + (($res.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' '))
}
finally {
    if ($locked) { & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release $owner | Out-Host }
}
