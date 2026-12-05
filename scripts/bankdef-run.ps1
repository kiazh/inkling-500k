# bankdef-run.ps1 - 500K bank default validation, one window:
#   1. 3.0/tail8 control vs the new 4.29/tail16 default (same window)
#   2. 4.5 / 5.0 / 4.096 GB fit tests (largest build, allocated <=12.5)
#   3. 10Q QA at 500K with the default bank, shipping sampler
param(
    [string]$Tag = 'bankdef',
    [int]$Decode = 16,
    [string]$Out = 'results\raw\bankdef'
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
function Clear-BankEnv {
    Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue
    Remove-Item Env:INKLING_BANK_MB -ErrorAction SilentlyContinue
    Remove-Item Env:INKLING_TAIL_SLOTS -ErrorAction SilentlyContinue
}

function Run-One([string]$name, $tail, $mb, [int]$dec) {
    Clear-BankEnv
    if ($null -ne $tail) { $env:INKLING_TAIL_SLOTS = "$tail" }
    if ($null -ne $mb) { $env:INKLING_BANK_MB = "$mb" }
    $out = Join-Path $Raw "$Tag-$name.md"
    $jsonl = Join-Path $Raw "$Tag-$name.jsonl"
    $err = Join-Path $Raw "$Tag-$name.err"
    $stdout = Join-Path $Raw "$Tag-$name.out"
    $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
        '--plan', $Plan, '--questions', $Qs, '--decode', "$dec", '--temp', '0',
        '--think-budget', '0', '--skip-fast-check', '--out', $out, '--jsonl', $jsonl)
    $t = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $err
    $t.Stop()
    $rec = $null
    if (Test-Path $jsonl) { $line = Get-Content $jsonl -TotalCount 1; if ($line) { $rec = $line | ConvertFrom-Json } }
    $errText = if (Test-Path $err) { Get-Content $err -Raw } else { '' }
    $dis = -1; $bar = -1; $plan = ''; $alloc = -1; $bankcfg = ''
    if ($errText -match 'commands/token: dispatch (\d+) barrier (\d+)') { $dis = [int]$Matches[1]; $bar = [int]$Matches[2] }
    if ($errText -match '(bank plan: .*)') { $plan = $Matches[1] }
    if ($errText -match 'allocated ([\d.]+) GB total') { $alloc = [double]$Matches[1] }
    if ($errText -match '(expert bank config: .*)') { $bankcfg = $Matches[1] }
    $row = [pscustomobject]@{
        name = $name; tail = $tail; bank_mb = $mb; decode = $dec
        p50 = if ($rec) { [double]$rec.p50_ms } else { -1 }
        tok_s = if ($rec) { [double]$rec.tok_s } else { -1 }
        cold_mb_tok = if ($rec) { [double]$rec.dec_cold_mb_tok } else { -1 }
        hit_pct = if ($rec) { [double]$rec.dec_hit_pct } else { -1 }
        dispatch = $dis; barrier = $bar; allocated_gb = $alloc
        exit = $p.ExitCode; plan = $plan; bank_config = $bankcfg
        wall_ms = [Math]::Round($t.Elapsed.TotalMilliseconds, 1)
    }
    Log ("{0}: p50 {1} tok/s {2} cold {3} MB/tok hit {4}% alloc {5} GB exit {6} | {7}" -f `
        $row.name, $row.p50, $row.tok_s, $row.cold_mb_tok, $row.hit_pct, $row.allocated_gb, $row.exit, $row.bank_config)
    return $row
}

Log "bankdef run $Tag start"
$control = Run-One 'control_3_0_8' 8 3000 $Decode
Start-Sleep -Seconds 10
$default = Run-One 'default_4_29_16' $null $null $Decode
$ratio = if ($control.p50 -gt 0 -and $default.p50 -gt 0) { $control.p50 / $default.p50 } else { -1 }
Log "A/B ratio (3.0/tail8 / 4.29/tail16) = $ratio"

$fits = @()
foreach ($cfg in @(@{n='fit_4500'; mb=4500}, @{n='fit_5000'; mb=5000}, @{n='fit_4096'; mb=4096})) {
    $fits += Run-One $cfg.n 16 $cfg.mb 8
    Start-Sleep -Seconds 5
}

# 10Q QA with the shipping sampler and the new default bank.
Clear-BankEnv
Log 'QA 10Q start (default bank, shipping sampler)'
& pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\qa-500k-ab.ps1') `
    -Arms dense -Seeds '11400714819323198485' -GateCount 10 -MinDense 6 -CkptTag srv30 2>&1 | Tee-Object (Join-Path $Raw "$Tag-qa.log")
$qaScore = -1
$scoreFile = Get-ChildItem (Join-Path $Root 'results\raw\qa-500k') -Filter '*dense-srv30*.score.txt' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($scoreFile) { $m = Select-String -Path $scoreFile.FullName -Pattern 'score:\s*(\d+)/(\d+)'; if ($m) { $qaScore = [int]$m.Matches[0].Groups[1].Value } }
Log "QA score $qaScore/10"

$best = @($control, $default, $fits | Where-Object { $_.exit -eq 0 -and $_.p50 -gt 0 }) | Sort-Object p50 | Select-Object -First 1
$largest = @($control, $default, $fits | Where-Object { $_.exit -eq 0 -and $_.allocated_gb -gt 0 -and $_.allocated_gb -le 12.5 }) | Sort-Object allocated_gb -Descending | Select-Object -First 1
$summary = [pscustomobject]@{
    tag = $Tag; ctx = 499995
    control = $control; default = $default
    ratio_control_over_default = [Math]::Round($ratio, 3)
    gate_1_5x = if ($ratio -ge 1.5) { 'PASS' } else { 'FAIL' }
    fits = $fits
    largest_le_12_5 = $largest
    qa_10q = $qaScore
    qa_gate = if ($qaScore -ge 6) { 'PASS' } else { 'FAIL' }
}
$summary | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $Raw "$Tag-summary.json") -Encoding utf8
$summary | ConvertTo-Json -Depth 6
Log "bankdef run $Tag done"
