# bank-sweep.ps1 - 500K expert-bank sweep, one prompt, one window.
#
# Tail slots {8,16,26} x bank MB {2048,3072,4096} plus the compiled default.
# Reports p50, tok/s, decode cold MB/token, hit %, dispatch/barrier, and the
# bank plan line. Wrap with window-gate.ps1 so ADMISSIBLE is printed first.
param(
    [string]$Tag = 'bank',
    [int]$Decode = 16,
    [string]$Out = 'results\raw\bank'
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

$configs = @(
    [pscustomobject]@{ name = 't8_b2048';  tail = 8;  mb = 2048 },
    [pscustomobject]@{ name = 't8_b3072';  tail = 8;  mb = 3072 },
    [pscustomobject]@{ name = 't8_b4096';  tail = 8;  mb = 4096 },
    [pscustomobject]@{ name = 't16_b2048'; tail = 16; mb = 2048 },
    [pscustomobject]@{ name = 't16_b3072'; tail = 16; mb = 3072 },
    [pscustomobject]@{ name = 't16_b4096'; tail = 16; mb = 4096 },
    [pscustomobject]@{ name = 't26_b2048'; tail = 26; mb = 2048 },
    [pscustomobject]@{ name = 't26_b3072'; tail = 26; mb = 3072 },
    [pscustomobject]@{ name = 't26_b4096'; tail = 26; mb = 4096 },
    [pscustomobject]@{ name = 'default';   tail = $null; mb = $null }
)

function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content (Join-Path $Raw "$Tag-driver.log") $l; Write-Host $l }

function Run-One($cfg) {
    Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue
    Remove-Item Env:INKLING_BANK_MB -ErrorAction SilentlyContinue
    Remove-Item Env:INKLING_TAIL_SLOTS -ErrorAction SilentlyContinue
    if ($null -ne $cfg.tail) { $env:INKLING_TAIL_SLOTS = "$($cfg.tail)" }
    if ($null -ne $cfg.mb) { $env:INKLING_BANK_MB = "$($cfg.mb)" }
    $out = Join-Path $Raw "$Tag-$($cfg.name).md"
    $jsonl = Join-Path $Raw "$Tag-$($cfg.name).jsonl"
    $err = Join-Path $Raw "$Tag-$($cfg.name).err"
    $stdout = Join-Path $Raw "$Tag-$($cfg.name).out"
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
        name = $cfg.name; tail = $cfg.tail; bank_mb = $cfg.mb
        p50 = if ($rec) { [double]$rec.p50_ms } else { -1 }
        tok_s = if ($rec) { [double]$rec.tok_s } else { -1 }
        cold_mb_tok = if ($rec) { [double]$rec.dec_cold_mb_tok } else { -1 }
        hit_pct = if ($rec) { [double]$rec.dec_hit_pct } else { -1 }
        dispatch = $dis; barrier = $bar; exit = $p.ExitCode
        plan = $plan; wall_ms = [Math]::Round($t.Elapsed.TotalMilliseconds, 1)
    }
    Log ("{0}: p50 {1} tok/s {2} cold {3} MB/tok hit {4}% dispatch {5} barrier {6} exit {7}" -f `
        $row.name, $row.p50, $row.tok_s, $row.cold_mb_tok, $row.hit_pct, $row.dispatch, $row.barrier, $row.exit)
    return $row
}

Log "bank sweep $Tag start"
$rows = @()
foreach ($c in $configs) { $rows += Run-One $c }
$ok = @($rows | Where-Object { $_.exit -eq 0 -and $_.p50 -gt 0 })
$base = $ok | Where-Object { $_.name -eq 't8_b3072' } | Select-Object -First 1
$best = $ok | Sort-Object p50 | Select-Object -First 1
$ratio = if ($base -and $best) { $base.p50 / $best.p50 } else { -1 }
$summary = [pscustomobject]@{
    tag = $Tag; ctx = 499995; decode = $Decode
    rows = $rows
    best = $best
    tail8_baseline = $base
    ratio_best_to_tail8 = [Math]::Round($ratio, 3)
    gate_1_5x = if ($ratio -ge 1.5) { 'PASS' } else { 'FAIL' }
}
$summary | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $Raw "$Tag-summary.json") -Encoding utf8
$summary | ConvertTo-Json -Depth 5
Log "bank sweep $Tag done: best $($best.name) p50 $($best.p50) ratio $ratio"
