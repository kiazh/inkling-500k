param(
    [Parameter(Mandatory = $true)][int]$ServerPid,
    [Parameter(Mandatory = $true)][string]$LogPath,
    [double]$StallMinutes = 5,
    [double]$DeadlineMinutes = 0,
    [int]$PagefileGrowthMiB = 512,
    [int]$PollSeconds = 10,
    [string]$ProgressPattern = 'prompt processing|n_gen =|eval time|prompt eval time|slot print_timing|model loaded|loading model'
)

$ErrorActionPreference = 'SilentlyContinue'
$started = Get-Date
$pf0 = (Get-CimInstance Win32_PageFileUsage).CurrentUsage
$lastProgress = $started
$lastProgressLine = ''
$reason = ''

while ($true) {
    if (-not (Get-Process -Id $ServerPid)) {
        $reason = 'server_exited'
        break
    }

    if (Test-Path $LogPath) {
        $tail = Get-Content -Path $LogPath -Tail 500 -ErrorAction SilentlyContinue
        $match = $tail | Where-Object { $_ -match $ProgressPattern } | Select-Object -Last 1
        if ($match -and $match -ne $lastProgressLine) {
            $lastProgress = Get-Date
            $lastProgressLine = $match.Trim()
        }
    }

    $pf = (Get-CimInstance Win32_PageFileUsage).CurrentUsage
    $growth = $pf - $pf0
    if ($growth -gt $PagefileGrowthMiB) {
        $reason = "pagefile_growth_mib=$growth"
        break
    }

    $elapsed = ((Get-Date) - $started).TotalMinutes
    if ($DeadlineMinutes -gt 0 -and $elapsed -gt $DeadlineMinutes) {
        $reason = "deadline_minutes=$([math]::Round($elapsed,2))"
        break
    }

    $stall = ((Get-Date) - $lastProgress).TotalMinutes
    if ($stall -gt $StallMinutes) {
        $reason = "stall_minutes=$([math]::Round($stall,2))"
        break
    }

    Start-Sleep -Seconds $PollSeconds
}

$payload = @(
    "reason=$reason",
    "at=$((Get-Date).ToString('o'))",
    "elapsed_minutes=$([math]::Round(((Get-Date) - $started).TotalMinutes,2))",
    "last_progress=$lastProgressLine"
) -join "`n"
$payload | Set-Content -Path (Join-Path (Split-Path $LogPath) 'watchdog.txt')
if ($reason -ne 'server_exited') {
    Stop-Process -Id $ServerPid -Force
}
