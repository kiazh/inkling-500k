# disp-census.ps1 - one GPU job: the m=1 dispatch census at 128K.
#
# Runs, under scripts/gpu-lock.ps1, in this order:
#   1. --count-commands           exact dispatches/barriers/copies for one token
#   2. --bench-visits             phase ablation: dispatch/barrier deltas
#   3. --bench-rpt                hot marginal us/occ per phase
#   4. INKLING_M1_LOG=all         exact matmul names/counts (one token)
#   5. legacy vs INKLING_FAST_FFNCTRL=1, decode 8, same window: p50
#
# Usage: pwsh scripts/disp-census.ps1
# Env: INKLING_SWA_LEGACY=1 (legacy SWA), BANK 3.0, TAIL 8 (matches dual-request).
param(
    [string]$Tag = 'c7',
    [int]$Ctx = 131072,
    [int]$Decode = 8,
    [string]$Out = 'results\raw\disp'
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

$env:INKLING_SWA_LEGACY = '1'
$env:INKLING_BANK_GB = '3.0'
$env:INKLING_TAIL_SLOTS = '8'

function Run-Engine([string]$name, [string[]]$extra) {
    $log = Join-Path $Raw "$name.log"
    $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', $Tag, '--ctx', "$Ctx",
        '--plan', $Plan, '--questions', $Qs, '--decode', "$Decode", '--temp', '0',
        '--think-budget', '0', '--skip-fast-check') + $extra
    Push-Location $Wd
    try {
        & $Exe @argv 2>&1 | Tee-Object -FilePath $log
    } finally { Pop-Location }
}

& (Join-Path $Root 'scripts\gpu-lock.ps1') acquire disp "disp-census $Tag ctx $Ctx"
try {
    Run-Engine 'count' @('--decode', '1', '--count-commands')
    Run-Engine 'visits' @('--bench-visits')
    Run-Engine 'rpt' @('--bench-rpt')
    $env:INKLING_M1_LOG = 'all'
    Run-Engine 'm1-all' @('--decode', '1', '--count-commands')
    Remove-Item Env:INKLING_M1_LOG
    Run-Engine 'e2e-legacy' @('--decode', "$Decode",
        '--out', (Join-Path $Raw 'e2e-legacy.md'),
        '--jsonl', (Join-Path $Raw 'e2e-legacy.jsonl'))
    $env:INKLING_FAST_FFNCTRL = '1'
    Run-Engine 'e2e-fastffnctrl' @('--decode', "$Decode",
        '--out', (Join-Path $Raw 'e2e-fastffnctrl.md'),
        '--jsonl', (Join-Path $Raw 'e2e-fastffnctrl.jsonl'))
    Remove-Item Env:INKLING_FAST_FFNCTRL
} finally {
    & (Join-Path $Root 'scripts\gpu-lock.ps1') release disp
}
Write-Host "census written to $Raw"
