# run-kvclamp.ps1 - one job: acquire kvclamp, certify the window, run the 500K
# clamp gate, release.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$cmd = "& pwsh -NoProfile -ExecutionPolicy Bypass -File '$Root\scripts\kv-clamp-gate.ps1' -Tag kvclamp"
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire kvclamp 'kv-clamp 500K control vs 0.41'
if ($LASTEXITCODE -ne 0) { throw 'gpu-lock acquire failed' }
try {
    & pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\window-gate.ps1') `
        -Tag kvclamp -FlushBench 'rust-engine\target-sub-c2\release\ffn-r4-bench.exe' -Command $cmd
    Write-Host "window-gate exit $LASTEXITCODE"
} finally {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release kvclamp
}
