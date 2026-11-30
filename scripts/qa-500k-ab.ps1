# qa-500k-ab: the product-context quality gate for sparse KV.
#
# Why this exists: at 16K the forced recent window (1,028 keys) is ~57% of an
# 11.34% union, so the selector only chooses ~774 keys. The 16K gate therefore
# tests a regime the method was not designed for. At 500K the same union is
# 56,700 keys and the selector chooses 55,672. This script scores the
# 20-question War and Peace fixture at the real 500K context.
#
# RULE, STATED BEFORE ANY NUMBER IS SEEN:
#   1. Dense must score >= 18/20. A lower dense score means the fixture or the
#      checkpoint is wrong; the arm is not a quality datum and the run stops.
#   2. sel-gpu keeps the flag if seed 1 scores >= 18/20 AND within 2 of dense.
#   3. If sel is within 2 but < 18/20, run seeds 2 and 3 and judge the 60-sample
#      total: keep if >= 54/60 and within 3 of dense over the same 60.
#   4. Anything else keeps --sel-gpu off. No post-hoc threshold changes.
param(
    [string[]]$Seeds = @('11400714819323198485'),
    [string[]]$Arms = @('dense', 'sel'),
    [int]$Retries = 3,
    [string]$Qdump = '',
    [double]$SelFrac = 0.055
)
if (-not $Qdump) { $Qdump = 'C:\Users\kiash\inkling-500k\results\raw\sel-fit\qdump-500k-k.bin' }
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
$Qs = Join-Path $Root 'fixtures\qa-500k-serve.tsv'
$Exe = Join-Path $Root 'rust-engine\target-sel\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
if (-not (Test-Path $Qs)) { throw "missing $Qs - run scripts/mk-qa-500k-serve.py" }
if (-not (Test-Path $Qdump)) { throw "missing $Qdump - run scripts/dump-fit-500k.ps1" }

function Run-Arm([string]$name, [string]$seed, [string[]]$extra, [hashtable]$envs) {
    $tag = "$name-s$seed"
    $out = Join-Path $Raw "qa-500k-$tag.txt"
    $err = Join-Path $Raw "qa-500k-$tag.err"
    $stdout = Join-Path $Raw "qa-500k-$tag.out"
    $jsonl = Join-Path $Raw "qa-500k-$tag.jsonl"
    for ($try = 1; $try -le $Retries; $try++) {
        Wait-Quiet
        Log "run $tag try $try"
        $old = @{}
        foreach ($k in $envs.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); Set-Item -Path "Env:$k" -Value $envs[$k] }
        $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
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
    $score = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture (Join-Path $Root 'fixtures\qa-groundtruth-500k.json') --transcript $out 2>&1
    $score | Set-Content -Path (Join-Path $Raw "qa-500k-$tag.score.txt") -Encoding utf8
    $fails = @()
    foreach ($line in $score) { $m = [regex]::Match($line, '^(n\d+)\s+\S+\s+FAIL'); if ($m.Success) { $fails += $m.Groups[1].Value } }
    $sm = [regex]::Match(($score -join "`n"), 'score:\s*(\d+)/(\d+)')
    $n = if ($sm.Success) { [int]$sm.Groups[1].Value } else { -1 }
    Log "SCORE $tag $n/20 fail=$(if ($fails.Count) { $fails -join ',' } else { '-' })"
    return $n
}

foreach ($seed in $Seeds) {
    $scores = @{}
    foreach ($arm in $Arms) {
        if ($arm -eq 'dense') {
            $scores[$arm] = Run-Arm 'dense' $seed @() @{}
        } elseif ($arm -eq 'sel') {
            $scores[$arm] = Run-Arm 'sel' $seed @('--sel-gpu', '--sel-frac', [string]$SelFrac, '--sel-fit-cache', (Join-Path $Fit 'qa500k-k'), '--sel-refit') @{ INKLING_SEL_QDUMP = $Qdump }
        }
    }
    Log "SEED $seed dense=$($scores['dense']) sel=$($scores['sel'])"
    if ($scores['dense'] -lt 18) { Log 'STOP: dense below 18/20, fixture or checkpoint wrong'; break }
    if ($scores['sel'] -lt ($scores['dense'] - 2)) { Log 'STOP: sel more than 2 below dense'; break }
}
Log 'qa-500k-ab complete'
