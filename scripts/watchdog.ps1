param(
    [Parameter(Mandatory = $true)][int]$ServerPid,
    [Parameter(Mandatory = $true)][string]$LogPath,
    [int]$StallMinutes = 5,
    [int]$PagefileGrowthMiB = 512,
    [int]$PollSeconds = 10
)

$ErrorActionPreference = 'SilentlyContinue'
$started = Get-Date
$pf0 = (Get-CimInstance Win32_PageFileUsage).CurrentUsage
$lastWrite = $started
$lastLength = -1

while ($true) {
    if (-not (Get-Process -Id $ServerPid)) {
        "server_exited at $((Get-Date).ToString('o'))" | Set-Content -Path (Join-Path (Split-Path $LogPath) 'watchdog.txt')
        break
    }

    $item = Get-Item $LogPath
    if ($item -and $item.Length -ne $lastLength) {
        $lastLength = $item.Length
        $lastWrite = Get-Date
    }

    $pf = (Get-CimInstance Win32_PageFileUsage).CurrentUsage
    $growth = $pf - $pf0
    if ($growth -gt $PagefileGrowthMiB) {
        "pagefile_growth_mib=$growth at $((Get-Date).ToString('o'))" | Set-Content -Path (Join-Path (Split-Path $LogPath) 'watchdog.txt')
        Stop-Process -Id $ServerPid -Force
        break
    }

    $stall = ((Get-Date) - $lastWrite).TotalMinutes
    if ($stall -gt $StallMinutes) {
        "stalled_minutes=$([math]::Round($stall,1)) at $((Get-Date).ToString('o'))" | Set-Content -Path (Join-Path (Split-Path $LogPath) 'watchdog.txt')
        Stop-Process -Id $ServerPid -Force
        break
    }

    Start-Sleep -Seconds $PollSeconds
}
