# Elevated GPU driver repair. Run as Administrator.
#
# Context (measured, see docs/gpu-driver.md):
#   * bound display driver is 32.0.21045.29003 (Nov 17) - the build that preceded
#     the Dec 7 boot loop. It was silently reinstalled at 03:00:55 on Dec 7,
#     undoing the earlier rollback to 32.0.21045.16010 (Oct 16).
#   * under Vulkan prefill this driver wedges: llama-bench sat 16 minutes with
#     7.7 s of CPU, GPU pinned at 80%, no TDR event, no WER report.
#   * the Oct 16 package is still in the driver store (u0205305.inf) and matches
#     this card's device id 1002:73DF.
#
# This script:
#   1. raises TdrDelay/TdrDdiDelay to 60 s so a long compute dispatch is not
#      reset by the OS (no power/voltage/clock change)
#   2. publishes the Oct 16 driver package
#   3. removes the Nov 17 package and lets PnP bind the Oct 16 one
#   4. blocks Windows Update from reinstalling a display driver
#
# Nothing here changes power limits, voltages, or clocks.

$ErrorActionPreference = 'Continue'
$logDir = 'C:\Users\kiash\inkling-500k\results\raw\gpu'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir 'driver-fix.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

$id = [Security.Principal.WindowsIdentity]::GetCurrent()
if (-not (New-Object Security.Principal.WindowsPrincipal($id)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Note 'NOT ELEVATED - aborting'
    exit 1
}
Note "elevated ok, user=$($id.Name)"
Note ("before: " + ((Get-CimInstance Win32_VideoController | Where-Object Name -match 'RX 6700').DriverVersion))

# 1. TDR timeout - protects long compute kernels from an OS reset.
$gd = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers'
Set-ItemProperty -Path $gd -Name TdrDelay    -Value 60 -Type DWord -Force
Set-ItemProperty -Path $gd -Name TdrDdiDelay -Value 60 -Type DWord -Force
Note "TdrDelay/TdrDdiDelay set to 60"

# 2. publish the good (Oct 16) package
$inf = 'C:\Windows\System32\DriverStore\FileRepository\u0205305.inf_amd64_0a0a37c758a0b24b\U0205305.INF'
if (-not (Test-Path $inf)) { Note "MISSING $inf - abort"; exit 1 }
Note "publishing 16010"
pnputil /add-driver $inf 2>&1 | ForEach-Object { Note "  | $_" }

# 3. remove the bad (Nov 17) package and rebind
Note "removing oem137.inf (29003)"
pnputil /delete-driver oem137.inf /uninstall /force 2>&1 | ForEach-Object { Note "  | $_" }

Note 'rescanning devices'
pnputil /scan-devices 2>&1 | ForEach-Object { Note "  | $_" }
Start-Sleep -Seconds 5

# 4. keep Windows Update out of display drivers
Set-ItemProperty -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\DriverSearching' -Name SearchOrderConfig -Value 0 -Type DWord -Force
$pol = 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\DriverSearching'
New-Item -Path $pol -Force | Out-Null
Set-ItemProperty -Path $pol -Name DontSearchWindowsUpdate -Value 1 -Type DWord -Force
Note 'Windows Update driver search disabled (SearchOrderConfig=0, DontSearchWindowsUpdate=1)'

Start-Sleep -Seconds 3
$after = (Get-CimInstance Win32_VideoController | Where-Object Name -match 'RX 6700')
Note ("after: version=" + $after.DriverVersion + " status=" + $after.Status + " err=" + $after.ConfigManagerErrorCode)
Get-PnpDevice -Class Display -ErrorAction SilentlyContinue | Select-Object FriendlyName,Status | Format-Table -AutoSize | Out-String | ForEach-Object { Note $_ }
Note 'DONE'
