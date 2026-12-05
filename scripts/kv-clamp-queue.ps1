# kv-clamp-queue.ps1 - wait for the lock, run the 500K clamp gate under window-gate,
# release. Retries if another waiter wins the acquire.
param(
    [string]$Tag = 'kvclamp',
    [int]$MaxHours = 4,
    [int]$PollSeconds = 30
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Raw = Join-Path $Root 'results\raw\kv-clamp'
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
$cmd = "& pwsh -NoProfile -ExecutionPolicy Bypass -File '$Root\scripts\kv-clamp-gate.ps1' -Tag '$Tag'"
$acquired = $false
for ($attempt = 1; $attempt -le 20; $attempt++) {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire kvclamp $cmd
    if ($LASTEXITCODE -eq 0) { $acquired = $true; break }
    Log "acquire attempt $attempt busy; waiting 30 s"
    Start-Sleep -Seconds 30
}
if (-not $acquired) { throw 'could not acquire gpu-lock' }
try {
    & pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\window-gate.ps1') `
        -Tag $Tag -FlushBench 'rust-engine\target\release\ffn-r4-bench.exe' -Command $cmd
    Log "window-gate exit $LASTEXITCODE"
} finally {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release kvclamp
}
Log "queue done"
