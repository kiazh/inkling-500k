# ffnctrl-gate.ps1 - same-window FFN-control fusion gate at 128K.
#
# Runs the control, INKLING_FAST_FFNCTRL=1, and the 10Q QA in one window.
# Wrap with scripts/window-gate.ps1 so the flush state is ADMISSIBLE.
#
# The "ffnctrl 34.16 ms" cell in results/raw/ab-an.log is the *skip* arm
# (A_FFNCTRL), not a fused kernel. This script measures the real fast path and
# the QA, not the skip.
param(
    [string]$Tag = 'ffnctrl',
    [int]$Decode = 32,
    [int]$QaDecode = 128,
    [string]$Model = 'models\inkling-ptqAn.gguf',
    [string]$Out = 'results\raw\ffnctrl'
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Exe = Join-Path $Root 'rust-engine\target\release\serve-500k.exe'
$ModelPath = Join-Path $Root $Model
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-q1.tsv'
$QaQs = Join-Path $Root 'fixtures\qa-500k-gate.tsv'
$QaFix = Join-Path $Root 'fixtures\qa-500k-gate.json'
$Raw = Join-Path $Root $Out
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Wd = Join-Path $Root 'rust-engine'
$env:INKLING_BANK_GB = '3.56'
$env:INKLING_TAIL_SLOTS = '26'

function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content (Join-Path $Raw "$Tag-driver.log") $l; Write-Host $l }

function Run-Arm([string]$name, [bool]$fast) {
    if ($fast) { $env:INKLING_FAST_FFNCTRL = '1' } else { Remove-Item Env:INKLING_FAST_FFNCTRL -ErrorAction SilentlyContinue }
    $out = Join-Path $Raw "$Tag-$name.md"
    $jsonl = Join-Path $Raw "$Tag-$name.jsonl"
    $err = Join-Path $Raw "$Tag-$name.err"
    $stdout = Join-Path $Raw "$Tag-$name.out"
    $argv = @($ModelPath, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'c7', '--ctx', '131072',
        '--plan', $Plan, '--questions', $Qs, '--decode', "$Decode", '--temp', '0',
        '--think-budget', '0', '--skip-fast-check', '--out', $out, '--jsonl', $jsonl)
    $t = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $err
    $t.Stop()
    $rec = $null
    if (Test-Path $jsonl) { $line = Get-Content $jsonl -TotalCount 1; if ($line) { $rec = $line | ConvertFrom-Json } }
    $errText = if (Test-Path $err) { Get-Content $err -Raw } else { '' }
    $dis = if ($errText -match 'commands/token: dispatch (\d+) barrier (\d+)') { [int]$Matches[1] } else { -1 }
    $bar = if ($errText -match 'commands/token: dispatch (\d+) barrier (\d+)') { [int]$Matches[2] } else { -1 }
    Log ("{0}: p50 {1} tok/s {2} dispatch {3} barrier {4} exit {5} wall {6:N0} ms" -f $name,
        $(if ($rec) { $rec.p50_ms } else { -1 }), $(if ($rec) { $rec.tok_s } else { -1 }), $dis, $bar, $p.ExitCode, $t.Elapsed.TotalMilliseconds)
    return [pscustomobject]@{ arm = $name; fast = $fast; p50 = if ($rec) { [double]$rec.p50_ms } else { -1 };
        tok_s = if ($rec) { [double]$rec.tok_s } else { -1 }; dispatch = $dis; barrier = $bar;
        exit = $p.ExitCode; wall_ms = [Math]::Round($t.Elapsed.TotalMilliseconds, 1) }
}

Log "ffnctrl gate $Tag start (model $Model)"
$control = Run-Arm 'control' $false
$fast = Run-Arm 'fast' $true

# 10Q QA with the fast path, c7 128K, k-fixture.
$env:INKLING_FAST_FFNCTRL = '1'
$qaOut = Join-Path $Raw "$Tag-qa-fast.md"
$qaJsonl = Join-Path $Raw "$Tag-qa-fast.jsonl"
$qaErr = Join-Path $Raw "$Tag-qa-fast.err"
$qaStdout = Join-Path $Raw "$Tag-qa-fast.out"
$qaArgv = @($ModelPath, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'c7', '--ctx', '131072',
    '--plan', $Plan, '--questions', $QaQs, '--decode', "$QaDecode", '--temp', '0',
    '--think-budget', '32', '--effort', 'high', '--skip-fast-check', '--out', $qaOut, '--jsonl', $qaJsonl)
$qa = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $qaArgv -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput $qaStdout -RedirectStandardError $qaErr
$scoreText = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture $QaFix --transcript $qaOut 2>&1
$scoreText | Set-Content (Join-Path $Raw "$Tag-qa-fast.score.txt") -Encoding utf8
$score = if (($scoreText -join "`n") -match 'score:\s*(\d+)/(\d+)') { [int]$Matches[1] } else { -1 }
$gate = if ($score -ge 9) { 'PASS' } else { 'FAIL' }
Log "QA fast: $score/10 $gate (exit $($qa.ExitCode))"

$summary = [pscustomobject]@{
    tag = $Tag; model = $Model; ctx = 131072; decode = $Decode
    control = $control; fast = $fast
    fast_delta_ms = [Math]::Round($fast.p50 - $control.p50, 2)
    qa_10q = $score; qa_gate = $gate
    gate_p50 = 36; gate_tok_s = 27
    p50_gate = if ($fast.p50 -le 36) { 'PASS' } else { 'FAIL' }
    tok_s_gate = if ($fast.tok_s -ge 27) { 'PASS' } else { 'FAIL' }
}
$summary | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $Raw "$Tag-summary.json") -Encoding utf8
$summary | ConvertTo-Json -Depth 5
Log "ffnctrl gate $Tag done"
