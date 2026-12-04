# flag-matrix: 128K, decode 32, one prompt, one lock, one window.
#
# Cells A-D on the current binary AF3D9E42: {--fused on/off} x {INKLING_FAST_FFNCTRL
# on/off}. Then the surviving old binaries (11:41 target-merged, 09:22 target-sub-b2)
# with the same flags as the fastest cell, for a same-window binary pair.
param(
    [string]$Owner = 'ab',
    [string]$Ctx = 131072,
    [string]$Tag = 'c7',
    [int]$Decode = 32
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wd = Join-Path $Root 'rust-engine'
$Lock = Join-Path $Root 'results\raw\gpu.lock'
$Raw = Join-Path $Root 'results\raw\quality-500k\ab'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$af3d = Join-Path $Root 'target-quality500\release\serve-500k.exe'
$old1 = Join-Path $Wd 'target-merged\release\serve-500k.exe'
$old2 = Join-Path $Wd 'target-sub-b2\release\serve-500k.exe'
$cells = @(
    @{ n = 'A-mode2-slow'; exe = $af3d; fused = $false; fast = $false },
    @{ n = 'B-fused-slow'; exe = $af3d; fused = $true;  fast = $false },
    @{ n = 'C-mode2-fast'; exe = $af3d; fused = $false; fast = $true  },
    @{ n = 'D-fused-fast'; exe = $af3d; fused = $true;  fast = $true  },
    @{ n = 'E-old1141-mode2-fast'; exe = $old1; fused = $false; fast = $true },
    @{ n = 'F-old0922-mode2-fast'; exe = $old2; fused = $false; fast = $true }
)
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire $Owner "flag matrix 128K decode $Decode"
if ($LASTEXITCODE -ne 0) { exit 3 }
$log = Join-Path $Root 'results\raw\gpu-locked-run.log'
foreach ($c in $cells) {
    $md = Join-Path $Raw "$($c.n).md"
    if (Test-Path $md) { "skip $($c.n)" | Add-Content $log; continue }
    $out = Join-Path $Raw "$($c.n).out"
    $err = Join-Path $Raw "$($c.n).log"
    $a = @(
        '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
        '--ckpt-dir', '..\results\raw\prefill-chain', '--ckpt-tag', $Tag,
        '--ctx', "$Ctx", '--plan', '..\fixtures\serve-500k-expert-plan.txt',
        '--questions', '..\results\raw\quality-500k\q1.tsv',
        '--decode', "$Decode", '--temp', '0', '--top-p', '1.0',
        '--seed', '0x9e3779b97f4a7c15', '--skip-fast-check',
        '--out', "..\results\raw\quality-500k\ab\$($c.n).md",
        '--jsonl', "..\results\raw\quality-500k\ab\$($c.n).jsonl"
    )
    if ($c.fused) { $a += '--fused' }
    if ($c.fast) { $env:INKLING_FAST_FFNCTRL = '1' } else { Remove-Item Env:INKLING_FAST_FFNCTRL -ErrorAction SilentlyContinue }
    $t0 = Get-Date
    $p = Start-Process -FilePath $c.exe -WorkingDirectory $Wd -ArgumentList ($a -join ' ') -PassThru -NoNewWindow `
        -RedirectStandardOutput $out -RedirectStandardError $err
    [pscustomobject]@{ owner = $Owner; pid = $p.Id; at = (Get-Date).ToString('o'); cmd = "matrix $($c.n)" } |
        ConvertTo-Json | Set-Content -Path $Lock -Encoding utf8
    $last = Get-Date
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 5
        if (((Get-Date) - $last).TotalMinutes -ge 5) {
            [pscustomobject]@{ owner = $Owner; pid = $p.Id; at = (Get-Date).ToString('o'); cmd = "matrix $($c.n)" } |
                ConvertTo-Json | Set-Content -Path $Lock -Encoding utf8
            $last = Get-Date
        }
    }
    $p.WaitForExit()
    "$(Get-Date -Format o) $Owner $($c.n) exit=$($p.ExitCode) wall=$([int]((Get-Date)-$t0).TotalSeconds)s" | Add-Content $log
}
Remove-Item Env:INKLING_FAST_FFNCTRL -ErrorAction SilentlyContinue
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release $Owner
"matrix complete $(Get-Date -Format o)" | Add-Content $log
