# run-bankab.ps1 - one job: acquire bank, window-gate, 3.0/tail8 vs 4.29/tail16.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$cmd = "& pwsh -NoProfile -ExecutionPolicy Bypass -File '$Root\scripts\bank-ab.ps1' -Tag bankab"
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire bank 'bank A/B 500K 3.0/8 vs 4.29/16'
if ($LASTEXITCODE -ne 0) { throw 'gpu-lock acquire failed' }
try {
    & pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\window-gate.ps1') `
        -Tag bankab -FlushBench 'rust-engine\target-sub-c2\release\ffn-r4-bench.exe' -Command $cmd -MaxMinutes 30
    Write-Host "window-gate exit $LASTEXITCODE"
} finally {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release bank
}
