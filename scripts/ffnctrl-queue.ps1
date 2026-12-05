# ffnctrl-queue.ps1 - wait for the one-GPU-job lock, then run the ffnctrl gate
# under window-gate (ADMISSIBLE state), then release.
param(
    [string]$Tag = 'ffnctrl',
    [int]$MaxHours = 4,
    [int]$PollSeconds = 30
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Raw = Join-Path $Root 'results\raw\ffnctrl'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Log = Join-Path $Raw "$Tag-queue.log"
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content $Log $l; Write-Host $l }
$start = Get-Date
while ($true) {
    if (((Get-Date) - $start).TotalHours -gt $MaxHours) { throw 'lock still busy past MaxHours' }
    $st = & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') status 2>&1 | Out-String
    if ($st -match '(?m)^free') { break }
    Log ("waiting: " + (($st -split "`n" | Where-Object { $_ -match 'owner|busy' }) -join ' '))
    Start-Sleep -Seconds $PollSeconds
}
Log 'lock free; acquiring ffnctrl'
$cmd = "& pwsh -NoProfile -ExecutionPolicy Bypass -File '$Root\scripts\ffnctrl-gate.ps1' -Tag '$Tag'"
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire ffnctrl $cmd
if ($LASTEXITCODE -ne 0) { throw "gpu-lock acquire failed ($LASTEXITCODE)" }
try {
    & pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\window-gate.ps1') `
        -Tag $Tag -FlushBench 'rust-engine\target\release\ffn-r4-bench.exe' -Command $cmd
    Log "window-gate exit $LASTEXITCODE"
} finally {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release ffnctrl
}
Log "queue done"
