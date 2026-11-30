# Bisect QA runner: one commit, one fixed-seed 16K QA run on q16d1.
# Builds the worktree's serve-500k, runs the fixture at budget 32, and scores it.
# Exit 0 = 10/10, 1 = below 10/10, 125 = skip (build/run failure).
param(
    [string]$Worktree = 'C:\Users\kiash\inkling-500k\wt-bisect',
    [string]$Tag = '',
    [string]$Seed = '11400714819323198485',
    [string[]]$ExtraArgs = @(),
    [int]$MaxTries = 3,
    [int]$QuietWaitSeconds = 240
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\regression-bisect'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$busyPat = '^(serve-500k|prefill-chain|prefill-chunk|prefill-gemm|prefill-attn|vk-bench|barrier-inst|attn-.*|wht-.*|graph48|llama-(cli|completion|perplexity))$'

function Log($m) {
    $line = "$(Get-Date -Format o) $m"
    Add-Content -Path (Join-Path $Raw 'bisect-driver.log') -Value $line
    Write-Host $line
}
function Stop-Llama {
    Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object {
        Log "kill llama-server pid $($_.Id)"
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
}
function GpuOwners {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $busyPat })
}
function Wait-Quiet([int]$seconds) {
    $start = Get-Date
    while ($true) {
        Stop-Llama
        $o = GpuOwners
        if ($o.Count -eq 0) { return $true }
        Log ("busy: " + (($o | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))
        if (((Get-Date) - $start).TotalSeconds -gt $seconds) { return $false }
        Start-Sleep -Seconds 3
    }
}

$sha = (& git -C $Worktree rev-parse --short=12 HEAD).Trim()
if (-not $Tag) { $Tag = $sha }
$base = Join-Path $Raw $Tag
if (Test-Path "$base.score.txt") {
    $existing = Get-Content "$base.score.txt" -Raw
    $m0 = [regex]::Match($existing, 'score:\s*(\d+)/10')
    if ($m0.Success) {
        $n0 = [int]$m0.Groups[1].Value
        Log "cached $Tag score $n0/10"
        if ($n0 -ge 10) { exit 0 } else { exit 1 }
    }
}

Log "build $Tag ($sha)"
Push-Location (Join-Path $Worktree 'rust-engine')
try {
    & cargo build --release --bin serve-500k --target-dir target-serve *> "$base.build.log"
    $buildExit = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($buildExit -ne 0) {
    Log "build failed $Tag exit $buildExit"
    exit 125
}

$Serve = Join-Path $Worktree 'rust-engine\target-serve\release\serve-500k.exe'
$Wd = Join-Path $Worktree 'rust-engine'
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$out = "$base.txt"; $jsonl = "$base.jsonl"; $err = "$base.err"; $stdout = "$base.out"
$argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d1', '--ctx', '16384',
    '--no-wht', '--plan', $Plan, '--questions', $Qs, '--decode', '320',
    '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0', '--effort', 'high',
    '--seed', $Seed, '--skip-fast-check', '--out', $out, '--jsonl', $jsonl) + $ExtraArgs

$ran = $false
for ($try = 1; $try -le $MaxTries; $try++) {
    Remove-Item $err, $stdout, $out -Force -ErrorAction SilentlyContinue
    if (-not (Wait-Quiet $QuietWaitSeconds)) {
        Log "gpu busy past ${QuietWaitSeconds}s on $Tag"
        exit 125
    }
    Log "run $Tag try $try"
    $t = Get-Date
    $p = Start-Process -FilePath $Serve -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $err
    $secs = [math]::Round(((Get-Date) - $t).TotalSeconds, 1)
    Log "  exit $($p.ExitCode) in $secs s"
    if ($p.ExitCode -eq 0 -and (Test-Path $out)) { $ran = $true; break }
    $tail = if (Test-Path $err) { (Get-Content $err -Tail 20) -join "`n" } else { '' }
    # Match the failure, not the success line "allocated N GB". The old
    # 'allocate' pattern retried a missing-file error three times because
    # the setup log contains "allocated".
    if ($tail -match 'Error: allocate|failed: A device memory|ERROR_OUT_OF_DEVICE_MEMORY|Error: build_bank|out of memory') {
        Log "  allocation failure; retry"
        Start-Sleep -Seconds 8
        continue
    }
    Log "  non-allocation failure; skip"
    exit 125
}
if (-not $ran) { Log "run failed after $MaxTries tries"; exit 125 }

$scoreOut = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture (Join-Path $Root 'fixtures\qa-gt16k.json') --transcript $out --gate 10 2>&1
$scoreOut | Set-Content -Path "$base.score.txt" -Encoding utf8
$text = ($scoreOut -join "`n")
$m = [regex]::Match($text, 'score:\s*(\d+)/10')
if (-not $m.Success) { Log "could not parse score for $Tag"; exit 125 }
$n = [int]$m.Groups[1].Value
$fails = @()
foreach ($line in $scoreOut) {
    $fm = [regex]::Match($line, '^(k\d+)\s+\S+\s+FAIL')
    if ($fm.Success) { $fails += $fm.Groups[1].Value }
}
$failStr = if ($fails.Count) { $fails -join ',' } else { '-' }
Log "SCORE $Tag $n/10 fail=$failStr"
if ($n -ge 10) { exit 0 } else { exit 1 }
