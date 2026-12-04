# Run one serve-500k job under the GPU lock and keep the lock valid.
#
# gpu-lock.ps1 records the acquiring shell's PID, which exits immediately; the
# watchdog then clears the lock and kills the newer of two model processes.
# This wrapper rewrites the lock with the serve's own PID and refreshes its
# timestamp every 5 minutes, so a 3-20 minute run is not killed mid-flight.
param(
    [Parameter(Mandatory)][string]$Owner,
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$Arguments,
    [Parameter(Mandatory)][string]$Out,
    [Parameter(Mandatory)][string]$Err,
    [int]$TimeoutS = 3600
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Lock = Join-Path $Root 'results\raw\gpu.lock'
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire $Owner $Arguments
if ($LASTEXITCODE -ne 0) { exit 3 }
$p = Start-Process -FilePath $Exe -ArgumentList $Arguments -PassThru -NoNewWindow `
    -RedirectStandardOutput $Out -RedirectStandardError $Err
"$Owner serve pid=$($p.Id) at $(Get-Date -Format o)" | Add-Content (Join-Path $Root 'results\raw\gpu-locked-run.log')
function Write-Lock {
    [pscustomobject]@{ owner = $Owner; pid = $p.Id; at = (Get-Date).ToString('o'); cmd = $Arguments } |
        ConvertTo-Json | Set-Content -Path $Lock -Encoding utf8
}
Write-Lock
$last = Get-Date
$t0 = Get-Date
while (-not $p.HasExited) {
    Start-Sleep -Seconds 5
    if (((Get-Date) - $last).TotalMinutes -ge 5) { Write-Lock; $last = Get-Date }
    if (((Get-Date) - $t0).TotalSeconds -ge $TimeoutS) { Stop-Process -Id $p.Id -Force; break }
}
$p.WaitForExit()
$code = $p.ExitCode
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release $Owner
"$Owner exit=$code wall=$([int]((Get-Date)-$t0).TotalSeconds)s" | Add-Content (Join-Path $Root 'results\raw\gpu-locked-run.log')
exit $code
