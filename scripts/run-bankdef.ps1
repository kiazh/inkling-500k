# run-bankdef.ps1 - one job: acquire bankdef, certify the window, validate the
# 500K default bank (A/B + fit tests + 10Q QA), release.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$cmd = "& pwsh -NoProfile -ExecutionPolicy Bypass -File '$Root\scripts\bankdef-run.ps1' -Tag bankdef"
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire bankdef '500K bank default 4.29/16 A/B + QA'
if ($LASTEXITCODE -ne 0) { throw 'gpu-lock acquire failed' }
try {
    & pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\window-gate.ps1') `
        -Tag bankdef -FlushBench 'rust-engine\target-sub-c2\release\ffn-r4-bench.exe' -Command $cmd -MaxMinutes 60
    Write-Host "window-gate exit $LASTEXITCODE"
} finally {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release bankdef
}
