# Run elevated: set the next boot to Safe Mode and stop the auto-repair loop.
$log = "C:\Users\kiash\inkling-500k\results\raw\safe-mode.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
"=== $(Get-Date -Format o) ===" | Out-File $log -Encoding utf8
& bcdedit /set '{default}' bootstatuspolicy IgnoreAllFailures *>> $log
& bcdedit /set '{default}' safeboot minimal *>> $log
"--- result ---" | Out-File $log -Append -Encoding utf8
& bcdedit /enum '{default}' *>> $log
# keep the window open so the operator can see the result
Get-Content $log | Write-Host
Start-Sleep -Seconds 8
