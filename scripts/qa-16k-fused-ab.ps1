# qa-16k-fused-ab: 3-seed QA, two-pass vs --fused, at 16K.
#
# Fused removes the score plane (0.776 GB) and 2 dispatches/visit; the
# identical-build 500K pair in results/raw/combined-ab/ is 87 ms two-pass vs
# 77 ms fused. The blocker is quality, not speed: a single seed read 8/10 vs
# 9/10. A 10-question gate cannot resolve that, so this runs 3 seeds per arm.
#
# This job is sized to COEXIST with a co-tenant 500K curve sweep: a small bank
# (INKLING_BANK_GB=0.8, INKLING_TAIL_SLOTS=12) keeps the job under ~5 GB. Both
# arms use the same bank, so the QA comparison is controlled; only wall time is
# affected. Device usage is logged per run.
#
# RULE, STATED BEFORE NUMBERS:
#   keep fused if it scores >=27/30 and is not below two-pass on any seed;
#   25-26/30 is undecided (do not land); <=24/30 keeps two-pass.
param(
    [string[]]$Seeds = @('11400714819323198485', '13787848793156543929', '10723151780598845931'),
    [int]$Retries = 2,
    # Empty = the engine default (5.10 GB bank). Set only to coexist with a
    # co-tenant; the QA score does not depend on the bank, the wall time does.
    [string]$BankGB = '',
    [string]$TailSlots = ''
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\fused-ab'
$Log = Join-Path $Raw 'fused-16k-driver.log'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Exe = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
function VramGB { $s = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.CookedValue -gt 100MB } | Measure-Object -Property CookedValue -Sum; if ($s.Sum) { [math]::Round($s.Sum / 1GB, 2) } else { 0 } }
function Run-Arm([string]$name, [string]$seed, [string[]]$extra) {
    $tag = "$name-s$seed"
    $out = Join-Path $Raw "qa-16k-$tag.txt"
    $err = Join-Path $Raw "qa-16k-$tag.err"
    $stdout = Join-Path $Raw "qa-16k-$tag.out"
    for ($try = 1; $try -le $Retries; $try++) {
        Log "run $tag try $try vram_before=$(VramGB) GB"
        if ($BankGB) { $env:INKLING_BANK_GB = $BankGB }
        if ($TailSlots) { $env:INKLING_TAIL_SLOTS = $TailSlots }
        $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d1', '--ctx', '16384',
            '--plan', $Plan, '--questions', $Qs, '--decode', '320',
            '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0', '--effort', 'high',
            '--seed', $seed, '--skip-fast-check', '--out', $out) + $extra
        $t = Get-Date
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $stdout -RedirectStandardError $err
        Remove-Item Env:INKLING_BANK_GB, Env:INKLING_TAIL_SLOTS -ErrorAction SilentlyContinue
        Log ("  exit {0} in {1:N1} s vram_after={2} GB" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds, (VramGB))
        if ($p.ExitCode -eq 0 -and (Test-Path $out)) { break }
        Start-Sleep -Seconds 20
    }
    $score = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture (Join-Path $Root 'fixtures\qa-gt16k.json') --transcript $out 2>&1
    $score | Set-Content -Path (Join-Path $Raw "qa-16k-$tag.score.txt") -Encoding utf8
    $fails = @()
    foreach ($line in $score) { $m = [regex]::Match($line, '^(k\d+)\s+\S+\s+FAIL'); if ($m.Success) { $fails += $m.Groups[1].Value } }
    $sm = [regex]::Match(($score -join "`n"), 'score:\s*(\d+)/(\d+)')
    $n = if ($sm.Success) { [int]$sm.Groups[1].Value } else { -1 }
    $p50 = ''
    if (Test-Path $out) { $m2 = [regex]::Match((Get-Content $out -Raw), 'p50 (\d+) ms'); if ($m2.Success) { $p50 = $m2.Groups[1].Value } }
    Log "SCORE $tag $n/10 p50=$p50 ms fail=$(if ($fails.Count) { $fails -join ',' } else { '-' })"
    return $n
}
$tot = @{ 'two' = 0; 'fused' = 0 }
$perSeed = @{}
foreach ($seed in $Seeds) {
    $two = Run-Arm 'two' $seed @()
    $fus = Run-Arm 'fused' $seed @('--fused')
    $tot['two'] += $two; $tot['fused'] += $fus
    $perSeed[$seed] = "$two/$fus"
    Log "SEED $seed two=$two fused=$fus"
}
Log "TOTAL two=$($tot['two'])/30 fused=$($tot['fused'])/30 per_seed=$($perSeed.Values -join ' ')"
Log 'fused-ab complete'
