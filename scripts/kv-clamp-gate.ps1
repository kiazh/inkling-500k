# kv-clamp-gate.ps1 - cheap 500K time control for the 66 B KV container.
#
# Same kernels, same blocks, only the global attention key bound is clamped:
#   INKLING_KV_CLAMP=0.41  -> floor(0.41 * n_keys) keys in scores AND vsum
#   control                -> n_keys
# Answers are wrong; this measures whether the KV read is the time term.
# Wrap with scripts/window-gate.ps1 so ADMISSIBLE is printed first.
param(
    [string]$Tag = 'kvclamp',
    [double]$Clamp = 0.41,
    [int]$Decode = 16,
    [string]$Out = 'results\raw\kv-clamp'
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
$env:INKLING_BANK_GB = '3.0'
$env:INKLING_TAIL_SLOTS = '8'

function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content (Join-Path $Raw "$Tag-driver.log") $l; Write-Host $l }

function Run-Arm([string]$name, [bool]$clampOn) {
    if ($clampOn) { $env:INKLING_KV_CLAMP = "$Clamp" } else { Remove-Item Env:INKLING_KV_CLAMP -ErrorAction SilentlyContinue }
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
    $dis = -1; $bar = -1
    if ($errText -match 'commands/token: dispatch (\d+) barrier (\d+)') { $dis = [int]$Matches[1]; $bar = [int]$Matches[2] }
    Log ("{0}: p50 {1} tok/s {2} dispatch {3} barrier {4} exit {5} wall {6:N0} ms" -f $name,
        $(if ($rec) { $rec.p50_ms } else { -1 }), $(if ($rec) { $rec.tok_s } else { -1 }), $dis, $bar, $p.ExitCode, $t.Elapsed.TotalMilliseconds)
    return [pscustomobject]@{ arm = $name; p50 = if ($rec) { [double]$rec.p50_ms } else { -1 };
        tok_s = if ($rec) { [double]$rec.tok_s } else { -1 }; dispatch = $dis; barrier = $bar;
        exit = $p.ExitCode; wall_ms = [Math]::Round($t.Elapsed.TotalMilliseconds, 1) }
}

Log "kv clamp gate $Tag start (clamp $Clamp, decode $Decode)"
$control = Run-Arm 'control' $false
$clamped = Run-Arm 'clamp' $true
$ratio = if ($control.p50 -gt 0) { $clamped.p50 / $control.p50 } else { -1 }
$drop = 1.0 - $ratio
$gate = if ($ratio -le 0.70) { 'PASS' } else { 'FAIL' }
$kvControl = 5.126
$kvClamp = 5.126 * $Clamp
$summary = [pscustomobject]@{
    tag = $Tag; ctx = 499995; decode = $Decode; clamp = $Clamp
    control = $control; clamped = $clamped
    ratio = [Math]::Round($ratio, 3); drop = [Math]::Round($drop, 3); gate = $gate
    kv_gb_control = $kvControl; kv_gb_clamp = [Math]::Round($kvClamp, 3)
    total_gb_control = 8.70; total_gb_clamp = [Math]::Round(8.70 - $kvControl + $kvClamp, 3)
    container_gb_control_7_94 = 7.94; container_gb_clamp = [Math]::Round(7.94 - $kvControl + $kvClamp, 3)
    implied_kv_ms = if ($drop -gt 0.01) { [Math]::Round(($control.p50 - $clamped.p50) / (1.0 - $Clamp), 1) } else { $null }
}
$summary | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $Raw "$Tag-summary.json") -Encoding utf8
$summary | ConvertTo-Json -Depth 5
Log "kv clamp gate $Tag done: ratio $ratio gate $gate"
