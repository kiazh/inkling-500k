# Repair the platform after moving an SSD from Z370 to Z590.
#
# Two separate problems, both caused by the hardware change:
#   1. Ghost devices from the old board (i7-8700, Z370 host bridge, Gigabyte ACPI device) stay in
#      the device tree. Windows Update matches them and offers 200-series chipset drivers, which
#      is why the real 500-series chipset devices never got an INF.
#   2. Board vendor utilities from the old board are still installed and autostart.
#
# Nothing here touches drivers in use by present devices. Ghost removal only targets instance IDs
# that cannot exist on the new board. Run with -Apply in an elevated shell.
#
#   pwsh -File tools\refresh-platform.ps1            # dry run, prints the plan
#   pwsh -File tools\refresh-platform.ps1 -Apply     # elevated
param(
    [switch]$Apply,
    [switch]$KeepVendorTools
)

$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$outDir = Join-Path $root 'results\raw\system'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$log = Join-Path $outDir ("refresh-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + ".log")

function Say($s) {
    $line = "$(Get-Date -Format 'HH:mm:ss')  $s"
    $line | Tee-Object -FilePath $log -Append | Out-Null
    Write-Host $s
}

$elevated = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
Say ("elevated: $elevated   apply: $Apply")
if ($Apply -and -not $elevated) { Say "refusing: -Apply needs an elevated shell"; exit 2 }

# --- 1. ghost devices from the previous platform -------------------------------------------
# Instance IDs are matched explicitly. A generic "remove every non-present device" pass would also
# delete offline Bluetooth pairings and unplugged USB peripherals, which is not the goal.
$ghostPatterns = @(
    'ACPI\\GENUINEINTEL.*I7-8700',        # old CPU package entries (one per core count)
    'PCI\\VEN_8086&DEV_3EC2',            # Z370 host bridge / DRAM controller
    'PCI\\VEN_8086&DEV_A2AF',            # Z370 USB 3.0 xHCI
    'ACPI\\PNP0C14\\GSADEV0',            # Gigabyte ACPI/WMI device
    'PCI\\VEN_8086&DEV_A2A1',            # 200-series PMC
    'PCI\\VEN_8086&DEV_A2C9',            # 200-series LPC
    'PCI\\VEN_8086&DEV_A290',            # 200-series PCIe root port 1
    'PCI\\VEN_8086&DEV_A2E7',            # 200-series PCIe root port 17
    'PCI\\VEN_8086&DEV_A2E9'             # 200-series PCIe root port 19
)

Say ""
Say "=== ghost devices from the old platform ==="
$ghosts = @()
foreach ($p in $ghostPatterns) {
    $hits = Get-PnpDevice -ErrorAction SilentlyContinue | Where-Object { $_.InstanceId -match $p -and -not $_.Present }
    if (-not $hits) { continue }
    foreach ($h in $hits) {
        Say ("  {0}  {1}" -f $h.FriendlyName, $h.InstanceId)
        $ghosts += $h
    }
}
Say ("  {0} ghost device(s)" -f $ghosts.Count)

if ($Apply -and $ghosts.Count) {
    foreach ($h in $ghosts) {
        $r = & pnputil /remove-device "$($h.InstanceId)" 2>&1
        if ($LASTEXITCODE -eq 0) { Say ("  removed " + $h.InstanceId) }
        else { Say ("  FAILED  " + $h.InstanceId + " :: " + ($r -join ' ')) }
    }
}

# --- 2. board vendor software from the old board --------------------------------------------
$slopPattern = 'EasyTune|RGB Fusion|@BIOS|APP Center|^SIV$|Gigabyte Speed|cFosSpeed|GService'
$uninstKeys = @(
    'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*'
)

Say ""
Say "=== board vendor software ==="
if ($KeepVendorTools) {
    Say "  skipped (-KeepVendorTools)"
} else {
    $apps = Get-ItemProperty $uninstKeys -ErrorAction SilentlyContinue |
            Where-Object { $_.DisplayName -and $_.DisplayName -match $slopPattern }
    # The same product is listed twice (InstallShield entry + MSI entry); uninstalling by product
    # code once is enough, so dedupe on the GUID.
    $byGuid = @{}
    foreach ($a in $apps) {
        if ($a.UninstallString -match '\{[0-9A-Fa-f\-]{36}\}') {
            $byGuid[$Matches[0].ToUpper()] = $a.DisplayName
        } else {
            $byGuid[("NONGUID:" + $a.DisplayName)] = $a.DisplayName
        }
    }
    foreach ($k in $byGuid.Keys) {
        $name = $byGuid[$k]
        if ($k -like 'NONGUID:*') {
            Say ("  {0}: no product code, uninstall manually" -f $name)
            continue
        }
        Say ("  {0}  {1}" -f $name, $k)
        if ($Apply) {
            $p = Start-Process msiexec.exe -ArgumentList @('/x', $k, '/qn', '/norestart') -Wait -PassThru
            Say ("     msiexec exit " + $p.ExitCode)
        }
    }
}

# Services that survive their uninstaller. Explicit names only: a regex containing "Gservice"
# also matches "GamingServices" (Xbox), and a loose vendor match can catch ASUS LightingService.
Say ""
Say "=== leftover vendor services ==="
$svcNames = @('EasyTuneEngineService', 'OCButtonService', 'HwmRecordService', 'MyService1', 'Gservice', 'cFosSpeedS', 'AdjustService')
foreach ($n in $svcNames) {
    $s = Get-Service -Name $n -ErrorAction SilentlyContinue
    if (-not $s) { continue }
    Say ("  {0}  {1}  {2}" -f $s.Name, $s.Status, $s.StartType)
    if ($Apply) {
        try { Stop-Service -Name $s.Name -Force -ErrorAction SilentlyContinue } catch {}
        try { Set-Service -Name $s.Name -StartupType Disabled -ErrorAction Stop; Say "     disabled" }
        catch { Say ("     could not disable: " + $_.Exception.Message.Split([char]10)[0]) }
    }
}

# --- 3. what still needs a driver -----------------------------------------------------------
Say ""
Say "=== devices still missing a driver ==="
$bad = Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue |
       Where-Object { $_.Status -eq 'Error' }
if (-not $bad) { Say "  none" }
foreach ($b in $bad) {
    Say ("  [{0}] {1}  ({2})" -f $b.Class, $b.FriendlyName, $b.InstanceId)
}
Say ""
Say "  These are fixed by the Intel Chipset Device Software (500 series) and the Intel"
Say "  Management Engine driver, or by Windows Update once the old ghosts are gone."

Say ""
Say ("log: " + $log) | Out-Null
Write-Host ""
Write-Host "log: $log" -ForegroundColor Cyan
