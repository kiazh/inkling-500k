# Post-reboot deep-context test.
# The previous run lost the Vulkan device after 5.7 min of sustained KV fill, with no
# Windows TDR/WER event. TdrDelay/TdrDdiDelay=60 only take effect at boot, so this runs
# once after the next logon to answer one question: does the same fill now survive?
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$log = Join-Path $root 'results\raw\qwen\postboot-deeptest.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

$gd = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers'
$boot = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime
Note "boot=$boot"
Note "TdrDelay=$((Get-ItemProperty $gd -Name TdrDelay -ErrorAction SilentlyContinue).TdrDelay) TdrDdiDelay=$((Get-ItemProperty $gd -Name TdrDdiDelay -ErrorAction SilentlyContinue).TdrDdiDelay)"
Note "driver=$((Get-CimInstance Win32_VideoController | Where-Object Name -match 'RX 6700').DriverVersion)"

# let the display stack settle after logon
Start-Sleep -Seconds 90

$model = Join-Path $root 'models\qwen4\iq1s\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'
if (-not (Test-Path $model)) { Note 'model missing - abort'; exit 1 }

Note '== deep fill 32768 then decode'
& pwsh -NoLogo -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'tools\run-long.ps1') `
    -P 0 -N 32 -D 32768 -Tag postboot-depth32k -Model $model -Ub 256 -Batch 1024 -MaxMinutes 30 2>&1 |
    ForEach-Object { Note "  $_" }

$errFile = Join-Path $root 'results\raw\qwen\long-postboot-depth32k.txt.err'
if (Test-Path $errFile) {
    $lost = Select-String -Path $errFile -Pattern 'DeviceLost|device lost' -Quiet -ErrorAction SilentlyContinue
    Note ("verdict: " + $(if ($lost) { 'DEVICE LOST AGAIN' } else { 'survived (no device loss in stderr)' }))
}
Note 'POSTBOOT DEEPTEST DONE'
