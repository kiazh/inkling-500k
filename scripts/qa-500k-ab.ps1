# qa-500k-ab: the product-context quality gate for sparse KV.
#
# Why this exists: at 16K the forced recent window (1,028 keys) is ~57% of an
# 11.34% union, so the selector only chooses ~774 keys. The 16K gate therefore
# tests a regime the method was not designed for. At 500K the same union is
# 56,700 keys and the selector chooses 55,672. This script scores the
# category-stratified 10-question gate at the real 500K context, with a Sigma
# fitted on the DISJOINT 10 fit questions (n04-05, p04-05, num03-04, r02-03,
# s02-03); the earlier k01-k10 fit was a regime shift (ans-t1000 9.43% vs
# 6.42% at the same union) and is not used.
#
# RULE, STATED BEFORE ANY NUMBER IS SEEN:
#   1. Dense must score >= 9/10. A lower dense score means the fixture or the
#      checkpoint is wrong; the arm is not a quality datum and the run stops.
#   2. sel-gpu keeps the flag if seed 1 scores >= 9/10 AND within 1 of dense.
#   3. Otherwise --sel-gpu stays off; a second/third seed is run only when the
#      first seed is within 1 of dense but below 9, and the 30-sample total
#      needs >= 27/30.
#   4. No post-hoc threshold changes.
param(
    [string[]]$Seeds = @('11400714819323198485'),
    [string[]]$Arms = @('dense', 'sel'),
    [int]$Retries = 3,
    [string]$Qdump = '',
    [double]$SelFrac = 0.055,
    [string]$QuestionsFile = 'C:\Users\kiash\inkling-500k\fixtures\qa-500k-gate.tsv',
    [string]$FixtureFile = 'C:\Users\kiash\inkling-500k\fixtures\qa-500k-gate.json',
    [int]$GateCount = 10,
    [int]$Tolerance = 1,
    [string]$CkptTag = 'srv30',
    [int]$MinDense = 0
)
if (-not $Qdump) { $Qdump = 'C:\Users\kiash\inkling-500k\results\raw\sel-fit\qdump-500k-fit.bin' }
if ($MinDense -le 0) { $MinDense = $GateCount - 1 }
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\qa-500k'
$Fit = Join-Path $Root 'results\raw\sel-fit'
$Log = Join-Path $Raw 'qa-500k-driver.log'
New-Item -ItemType Directory -Force -Path $Raw, $Fit | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('serve-500k','prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench','attn-match','attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht')
function GpuBusy { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName -or $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|wht-serve$)' }) }
function Wait-Quiet {
    for ($k = 0; $k -lt 240; $k++) {
        $g = GpuBusy
        if ($g.Count -eq 0) { return }
        if ($k % 6 -eq 0) { Log "wait busy: $(($g | ForEach-Object { $_.ProcessName }) -join ',')" }
        Start-Sleep -Seconds 5
    }
    throw 'gpu busy'
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = $QuestionsFile
$Exe = Join-Path $Root 'rust-engine\target\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
if (-not (Test-Path $Qs)) { throw "missing $Qs - run scripts/mk-qa-500k-serve.py" }
if (-not (Test-Path $Qdump)) { throw "missing $Qdump - run scripts/dump-fit-500k.ps1" }

function Run-Arm([string]$name, [string]$seed, [string[]]$extra, [hashtable]$envs) {
    $tag = "$name-$CkptTag-s$seed"
    $out = Join-Path $Raw "qa-500k-$tag.txt"
    $err = Join-Path $Raw "qa-500k-$tag.err"
    $stdout = Join-Path $Raw "qa-500k-$tag.out"
    $jsonl = Join-Path $Raw "qa-500k-$tag.jsonl"
    for ($try = 1; $try -le $Retries; $try++) {
        Wait-Quiet
        Log "run $tag try $try"
        $old = @{}
        foreach ($k in $envs.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); Set-Item -Path "Env:$k" -Value $envs[$k] }
        $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', $CkptTag, '--ctx', '499995',
            '--plan', $Plan, '--questions', $Qs, '--decode', '320',
            '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0', '--effort', 'high',
            '--seed', $seed, '--skip-fast-check', '--out', $out, '--jsonl', $jsonl) + $extra
        $t = Get-Date
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $stdout -RedirectStandardError $err
        foreach ($k in $envs.Keys) { if ($null -eq $old[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item -Path "Env:$k" -Value $old[$k] } }
        Log ("  exit {0} in {1:N1} s" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
        if ($p.ExitCode -eq 0 -and (Test-Path $out)) { break }
        Start-Sleep -Seconds 5
    }
    $score = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture $FixtureFile --transcript $out 2>&1
    $score | Set-Content -Path (Join-Path $Raw "qa-500k-$tag.score.txt") -Encoding utf8
    $fails = @()
    foreach ($line in $score) { $m = [regex]::Match($line, '^(n\d+)\s+\S+\s+FAIL'); if ($m.Success) { $fails += $m.Groups[1].Value } }
    $sm = [regex]::Match(($score -join "`n"), 'score:\s*(\d+)/(\d+)')
    $n = if ($sm.Success) { [int]$sm.Groups[1].Value } else { -1 }
    Log "SCORE $tag $n/$GateCount fail=$(if ($fails.Count) { $fails -join ',' } else { '-' })"
    return $n
}

foreach ($seed in $Seeds) {
    $scores = @{}
    foreach ($arm in $Arms) {
        if ($arm -eq 'dense') {
            $scores[$arm] = Run-Arm 'dense' $seed @() @{}
        } elseif ($arm -eq 'sel') {
            $fitCache = Join-Path $Fit ('qa500k-' + [IO.Path]::GetFileNameWithoutExtension($Qdump))
            $scores[$arm] = Run-Arm 'sel' $seed @('--sel-gpu', '--sel-frac', [string]$SelFrac, '--sel-fit-cache', $fitCache, '--sel-refit') @{ INKLING_SEL_QDUMP = $Qdump }
        }
    }
    Log "SEED $seed dense=$($scores['dense']) sel=$($scores['sel'])"
    if ($scores['dense'] -lt $MinDense) { Log "STOP: dense below $MinDense/$GateCount, fixture or checkpoint wrong"; break }
    if ($scores['sel'] -lt $MinDense) { Log "STOP: sel below $MinDense/$GateCount"; break }
    if ($scores['sel'] -lt ($scores['dense'] - $Tolerance)) { Log "STOP: sel more than $Tolerance below dense"; break }
}
Log 'qa-500k-ab complete'
