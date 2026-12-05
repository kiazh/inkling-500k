# bank-ab.ps1 - clean same-window 500K A/B: 3.0 GB/tail8 vs 4.29 GB/tail16.
# The 4.29 plan is the one measured at 79.6 ms in run75 (pin 3.35 / tail 16 /
# host 4.21); this run tests it beside the 3.0/tail8 control.
param(
    [string]$Tag = 'bankab',
    [int]$Decode = 16,
    [string]$Out = 'results\raw\bank-ab'
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Exe = Join-Path $Root 'rust-engine\target\release\serve-500k.exe'
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-q1.tsv'
$Raw = Join-Path $Root $Out
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Wd = Join-Path $Root 'rust-engine'

function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content (Join-Path $Raw "$Tag-driver.log") $l; Write-Host $l }

function Run-One([string]$name, [int]$tail, [int]$mb) {
    Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue
    $env:INKLING_BANK_MB = "$mb"
    $env:INKLING_TAIL_SLOTS = "$tail"
    $out = Join-Path $Raw "$Tag-$name.md"
    $jsonl = Join-Path $Raw "$Tag-$name.jsonl"
    $err = Join-Path $Raw "$Tag-$name.err"
    $stdout = Join-Path $Raw "$Tag-$name.out"
    $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
        '--plan', $Plan, '--questions', $Qs, '--decode', "$Decode", '--temp', '0',
        '--think-budget', '0', '--skip-fast-check', '--out', $out, '--jsonl', $jsonl)
    $t = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $err
    $t.Stop()
    $rec = $null
    if (Test-Path $jsonl) { $line = Get-Content $jsonl -TotalCount 1; if ($line) { $rec = $line | ConvertFrom-Json } }
    $errText = if (Test-Path $err) { Get-Content $err -Raw } else { '' }
    $dis = -1; $bar = -1; $plan = ''
    if ($errText -match 'commands/token: dispatch (\d+) barrier (\d+)') { $dis = [int]$Matches[1]; $bar = [int]$Matches[2] }
    if ($errText -match '(bank plan: .*)') { $plan = $Matches[1] }
    $row = [pscustomobject]@{
        name = $name; tail = $tail; bank_mb = $mb
        p50 = if ($rec) { [double]$rec.p50_ms } else { -1 }
        tok_s = if ($rec) { [double]$rec.tok_s } else { -1 }
        cold_mb_tok = if ($rec) { [double]$rec.dec_cold_mb_tok } else { -1 }
        hit_pct = if ($rec) { [double]$rec.dec_hit_pct } else { -1 }
        dispatch = $dis; barrier = $bar; exit = $p.ExitCode
        plan = $plan; wall_ms = [Math]::Round($t.Elapsed.TotalMilliseconds, 1)
    }
    Log ("{0}: p50 {1} tok/s {2} cold {3} MB/tok hit {4}% exit {5} plan {6}" -f `
        $row.name, $row.p50, $row.tok_s, $row.cold_mb_tok, $row.hit_pct, $row.exit, $row.plan)
    return $row
}

Log "bank A/B $Tag start"
$control = Run-One 't8_b3000' 8 3000
Start-Sleep -Seconds 15
$candidate = Run-One 't16_b4290' 16 4290
$ratio = if ($control.p50 -gt 0 -and $candidate.p50 -gt 0) { $control.p50 / $candidate.p50 } else { -1 }
$summary = [pscustomobject]@{
    tag = $Tag; ctx = 499995; decode = $Decode
    control = $control; candidate = $candidate
    ratio = [Math]::Round($ratio, 3)
    gate_1_5x = if ($ratio -ge 1.5) { 'PASS' } else { 'FAIL' }
}
$summary | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $Raw "$Tag-summary.json") -Encoding utf8
$summary | ConvertTo-Json -Depth 5
Log "bank A/B $Tag done: ratio $ratio"
