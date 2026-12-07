# Registry-only GPU stability change. Run as Administrator.
#
# Rationale (measured):
#   * Vulkan prefill of a long prompt wedges the device: process stuck 16 min with
#     7.7 s CPU, GPU pinned at 80%, and NO system-level TDR (4101), WER report, or
#     bugcheck was recorded. VRAM was not exhausted (KV 2720+680 MiB of 10 GB).
#   * Default TdrDelay is 2 s. A compute dispatch that exceeds it makes the OS
#     reset the GPU underneath an in-flight driver call, which presents exactly as
#     a dead device with nothing useful in the event log.
#   * Raising the delay does not change power, voltage, clock or the driver package.
#
# Reversible: delete the two values to return to Windows defaults.

$ErrorActionPreference = 'Stop'
$logDir = 'C:\Users\kiash\inkling-500k\results\raw\gpu'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir 'tdr.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

$id = [Security.Principal.WindowsIdentity]::GetCurrent()
if (-not (New-Object Security.Principal.WindowsPrincipal($id)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Note 'NOT ELEVATED - abort'
    exit 1
}

$gd = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers'
Note "before: TdrDelay=$((Get-ItemProperty $gd -Name TdrDelay -ErrorAction SilentlyContinue).TdrDelay) TdrDdiDelay=$((Get-ItemProperty $gd -Name TdrDdiDelay -ErrorAction SilentlyContinue).TdrDdiDelay) TdrLevel=$((Get-ItemProperty $gd -Name TdrLevel -ErrorAction SilentlyContinue).TdrLevel)"

Set-ItemProperty -Path $gd -Name TdrDelay    -Value 60 -Type DWord -Force
Set-ItemProperty -Path $gd -Name TdrDdiDelay -Value 60 -Type DWord -Force

Note "after: TdrDelay=$((Get-ItemProperty $gd -Name TdrDelay).TdrDelay) TdrDdiDelay=$((Get-ItemProperty $gd -Name TdrDdiDelay).TdrDdiDelay)"
Note "driver package untouched: $((Get-CimInstance Win32_VideoController | Where-Object Name -match 'RX 6700').DriverVersion)"
Note 'DONE (takes effect on next boot / driver restart)'
