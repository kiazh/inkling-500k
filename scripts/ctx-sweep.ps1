# ctx-sweep: one binary, one window, five contexts, identical flags.
#
# 16K (q16d3) -> 32K/64K/128K (c7 resized) -> 500K (srv30). One question (k01),
# decode 128, temp 0, INKLING_FAST_FFNCTRL=1 (set by the caller), --skip-fast-check.
# The lock is acquired once and patched to the live serve PID for each cell, so
# the watchdog never sees a duplicate. No cell overlaps another.
param(
    [string]$Owner = 'ctxsweep',
    [string]$Exe = 'C:\Users\kiash\inkling-500k\target-quality500\release\serve-500k.exe',
    [int]$Decode = 128,
    [string]$OutDir = 'results\raw\quality-500k\sweep'
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wd = Join-Path $Root 'rust-engine'
$Lock = Join-Path $Root 'results\raw\gpu.lock'
$Raw = Join-Path $Root $OutDir
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$cells = @(
    @{ n = '16k-q16d3';  tag = 'q16d3'; ctx = 16384 },
    @{ n = '32k-c7';     tag = 'c7';    ctx = 32768 },
    @{ n = '64k-c7';     tag = 'c7';    ctx = 65536 },
    @{ n = '128k-c7';    tag = 'c7';    ctx = 131072 },
    @{ n = '500k-srv30'; tag = 'srv30'; ctx = 499995 }
)
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire $Owner "ctx sweep 16K-500K decode $Decode"
if ($LASTEXITCODE -ne 0) { exit 3 }
$log = Join-Path $Root 'results\raw\gpu-locked-run.log'
foreach ($c in $cells) {
    $md = Join-Path $Raw "$($c.n).md"
    $jsonl = Join-Path $Raw "$($c.n).jsonl"
    $out = Join-Path $Raw "$($c.n).out"
    $err = Join-Path $Raw "$($c.n).log"
    if (Test-Path $md) { "skip $($c.n) (exists)" | Add-Content $log; continue }
    $a = @(
        '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
        '--ckpt-dir', '..\results\raw\prefill-chain', '--ckpt-tag', $c.tag,
        '--ctx', "$($c.ctx)", '--plan', '..\fixtures\serve-500k-expert-plan.txt',
        '--questions', '..\results\raw\quality-500k\q1.tsv',
        '--decode', "$Decode", '--temp', '0', '--top-p', '1.0',
        '--seed', '0x9e3779b97f4a7c15', '--skip-fast-check', '--fused',
        '--out', "..\$OutDir\$($c.n).md", '--jsonl', "..\$OutDir\$($c.n).jsonl"
    ) -join ' '
    $t0 = Get-Date
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $a -PassThru -NoNewWindow `
        -RedirectStandardOutput $out -RedirectStandardError $err
    [pscustomobject]@{ owner = $Owner; pid = $p.Id; at = (Get-Date).ToString('o'); cmd = "sweep $($c.n)" } |
        ConvertTo-Json | Set-Content -Path $Lock -Encoding utf8
    $last = Get-Date
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 5
        if (((Get-Date) - $last).TotalMinutes -ge 5) {
            [pscustomobject]@{ owner = $Owner; pid = $p.Id; at = (Get-Date).ToString('o'); cmd = "sweep $($c.n)" } |
                ConvertTo-Json | Set-Content -Path $Lock -Encoding utf8
            $last = Get-Date
        }
    }
    $p.WaitForExit()
    "$(Get-Date -Format o) $Owner $($c.n) exit=$($p.ExitCode) wall=$([int]((Get-Date)-$t0).TotalSeconds)s" | Add-Content $log
}
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release $Owner
"sweep complete $(Get-Date -Format o)" | Add-Content $log
