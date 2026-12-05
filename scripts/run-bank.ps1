# run-bank.ps1 - one job: acquire bank, certify the window, run the 500K bank sweep.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$cmd = "& pwsh -NoProfile -ExecutionPolicy Bypass -File '$Root\scripts\bank-sweep.ps1' -Tag bank"
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire bank 'bank sweep 500K tail x bank'
if ($LASTEXITCODE -ne 0) { throw 'gpu-lock acquire failed' }
try {
    & pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\window-gate.ps1') `
        -Tag bank -FlushBench 'rust-engine\target-sub-c2\release\ffn-r4-bench.exe' -Command $cmd -MaxMinutes 60
    Write-Host "window-gate exit $LASTEXITCODE"
} finally {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release bank
}
