param([int]$TimeoutMin = 180)
$deadline = (Get-Date).AddMinutes($TimeoutMin)
while ((Get-Date) -lt $deadline) {
    $p = Get-Process -Name llama-server, vk-bench, llama-cli -ErrorAction SilentlyContinue
    if (-not $p) {
        Write-Output "gpu_free at $((Get-Date).ToString('o'))"
        exit 0
    }
    $names = ($p | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','
    Write-Output "gpu_busy $names at $((Get-Date).ToString('o'))"
    Start-Sleep -Seconds 20
}
Write-Output "gpu_wait_timeout"
exit 1
