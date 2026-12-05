# post-v40c-queue.ps1 - one waiter, two sequential gates after the v40c capture:
#   1. ffnctrl 128K gate (previous task, pending)
#   2. kv-clamp 500K gate (current task)
# Each acquires/releases the lock; the single waiter avoids the acquire race.
param(
    [int]$MaxHours = 4,
    [int]$PollSeconds = 30
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Raw = Join-Path $Root 'results\raw\post-v40c'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Log = Join-Path $Raw 'queue.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content $Log $l; Write-Host $l }
$start = Get-Date
while ($true) {
    if (((Get-Date) - $start).TotalHours -gt $MaxHours) { throw 'lock still busy past MaxHours' }
    $st = & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') status 2>&1 | Out-String
    if ($st -match '(?m)^free') { break }
    Log ("waiting: " + (($st -split "`n" | Where-Object { $_ -match 'owner|busy' }) -join ' '))
    Start-Sleep -Seconds $PollSeconds
}
Log 'lock free; running ffnctrl gate first'
$ff = "& pwsh -NoProfile -ExecutionPolicy Bypass -File '$Root\scripts\ffnctrl-gate.ps1' -Tag 'ffnctrl'"
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire ffnctrl $ff
if ($LASTEXITCODE -eq 0) {
    try {
        & pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\window-gate.ps1') `
            -Tag ffnctrl -FlushBench 'rust-engine\target\release\ffn-r4-bench.exe' -Command $ff
        Log "ffnctrl window-gate exit $LASTEXITCODE"
    } finally { & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release ffnctrl }
} else { Log 'ffnctrl acquire busy; skipping to clamp' }
Log 'running kv-clamp gate'
$kv = "& pwsh -NoProfile -ExecutionPolicy Bypass -File '$Root\scripts\kv-clamp-gate.ps1' -Tag 'kvclamp'"
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire kvclamp $kv
if ($LASTEXITCODE -eq 0) {
    try {
        & pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\window-gate.ps1') `
            -Tag kvclamp -FlushBench 'rust-engine\target\release\ffn-r4-bench.exe' -Command $kv
        Log "kvclamp window-gate exit $LASTEXITCODE"
    } finally { & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release kvclamp }
} else { Log 'kvclamp acquire busy' }
Log 'queue done'
