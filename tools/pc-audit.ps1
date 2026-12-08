# Read-only inventory: board vendor software, driver packages, and driver updates available.
#
#   pwsh -File tools\pc-audit.ps1
#   pwsh -File tools\pc-audit.ps1 -UpdateSearch     # slower: also query Windows Update for drivers
#
# Nothing is changed. This exists because "update all my drivers" is how machines stop booting:
# the honest picture is which packages you have, which are stale duplicates, and what Windows
# Update itself offers. Vendor web pages are a last resort, not a first one.
param(
    [switch]$UpdateSearch,
    [string]$OutDir = 'results\raw\system'
)

$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$outDir = Join-Path $root $OutDir
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$report = Join-Path $outDir ("audit-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + ".txt")
$lines = New-Object System.Collections.Generic.List[string]

function Say($s) { $lines.Add($s); Write-Host $s }
function Head($s) { Say ""; Say ("=" * 70); Say $s; Say ("=" * 70) }

# Board utilities are the only software here that is tied to the physical motherboard.
$slopPattern = 'Gigabyte|GIGABYTE|AORUS|Aorus|APP Center|EasyTune|RGB Fusion|@BIOS|\bSIV\b|Cloud Station|Xpress|Ambient|3D OSD|Game Boost|Smart Fan|AutoGreen|ON_OFF|cFosSpeed|Gigabyte Speed'
$uninstKeys = @(
    'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*'
)

Head "board vendor software"
$apps = Get-ItemProperty $uninstKeys -ErrorAction SilentlyContinue |
        Where-Object { $_.DisplayName -and $_.DisplayName -match $slopPattern }
if (-not $apps) { Say "  none found" }
foreach ($a in $apps | Sort-Object DisplayName) {
    Say ("  {0}  [{1}]  {2}" -f $a.DisplayName, $a.DisplayVersion, $a.Publisher)
    Say ("     uninstall: {0}" -f $a.UninstallString)
}

Head "vendor services"
$svcs = Get-CimInstance Win32_Service | Where-Object {
    $_.PathName -and ($_.PathName -match $slopPattern -or $_.Name -match 'EasyTune|OCButton|HwmRecord|MyService1|Gservice|cFosSpeed')
}
if (-not $svcs) { Say "  none" }
foreach ($s in $svcs | Sort-Object Name) {
    Say ("  {0,-28} {1,-9} {2,-9} {3}" -f $s.Name, $s.State, $s.StartMode, ($s.PathName -replace '"', ''))
}

Head "vendor scheduled tasks"
$tasks = Get-ScheduledTask -ErrorAction SilentlyContinue | Where-Object {
    $_.TaskName -match 'Gigabyte|AORUS|EasyTune|RGB|APP Center|SIV|@BIOS|cFosSpeed' -or
    $_.TaskPath -match 'Gigabyte|AORUS'
}
if (-not $tasks) { Say "  none" }
foreach ($t in $tasks) { Say ("  {0}{1}   [{2}]" -f $t.TaskPath, $t.TaskName, $t.State) }

Head "third-party driver packages (pnputil)"
$pnp = & pnputil /enum-drivers 2>$null
$pkgs = @(); $cur = @{}
foreach ($ln in $pnp) {
    if ($ln -match '^Published Name:\s*(.+)$')      { if ($cur.Count) { $pkgs += [pscustomobject]$cur }; $cur = @{ Published = $Matches[1].Trim() } }
    elseif ($ln -match '^Original Name:\s*(.+)$')   { $cur.Orig = $Matches[1].Trim() }
    elseif ($ln -match '^Provider Name:\s*(.+)$')   { $cur.Provider = $Matches[1].Trim() }
    elseif ($ln -match '^Class Name:\s*(.+)$')      { $cur.Class = $Matches[1].Trim() }
    elseif ($ln -match '^Driver Version:\s*(.+)$')  { $cur.Version = $Matches[1].Trim() }
}
if ($cur.Count) { $pkgs += [pscustomobject]$cur }

Say ("  {0} third-party packages" -f $pkgs.Count)
Say ""
Say ("  {0,-12} {1,-28} {2,-16} {3}" -f 'CLASS', 'PROVIDER', 'VERSION', 'PACKAGE')
foreach ($p in $pkgs | Sort-Object Class, Provider) {
    Say ("  {0,-12} {1,-28} {2,-16} {3}" -f $p.Class, $p.Provider, $p.Version, $p.Published)
}

# Two packages for the same class and provider usually means an upgrade left the old one behind.
Head "possible stale duplicates (same provider+class, more than one package)"
$dupes = $pkgs | Group-Object Provider, Class | Where-Object { $_.Count -gt 1 }
if (-not $dupes) { Say "  none" }
foreach ($g in $dupes) {
    Say ("  {0}  ({1} packages)" -f $g.Name, $g.Count)
    foreach ($p in $g.Group) { Say ("     {0}  {1}" -f $p.Version, $p.Published) }
}

Head "current device drivers (key classes)"
$want = 'Display|System|Net|SCSIAdapter|MEDIA|USB|HIDClass|Bluetooth'
Get-CimInstance Win32_PnPSignedDriver -ErrorAction SilentlyContinue |
    Where-Object { $_.DeviceClass -match $want -and $_.DeviceName } |
    Sort-Object DeviceClass, DeviceName |
    ForEach-Object {
        Say ("  {0,-13} {1,-46} {2,-20} {3}" -f $_.DeviceClass, $_.DeviceName,
             $_.DriverVersion, ($_.DriverDate -replace '^(\d{4})(\d{2})(\d{2}).*', '$1-$2-$3'))
    }

if ($UpdateSearch) {
    Head "driver updates offered by Windows Update (not installed)"
    try {
        $session = New-Object -ComObject Microsoft.Update.Session
        $searcher = $session.CreateUpdateSearcher()
        $found = $false
        foreach ($sid in @('7971f918-a847-4430-9279-4a52d1efe18d', $null)) {
            try {
                if ($sid) { $searcher.ServiceID = $sid }
                $res = $searcher.Search("IsInstalled=0 and Type='Driver'")
                $found = $true
                if ($res.Updates.Count -eq 0) { Say "  none offered" }
                foreach ($u in $res.Updates) {
                    Say ("  {0}" -f $u.Title)
                    Say ("     vendor={0} model={1} version={2} date={3}" -f `
                         $u.DriverManufacturer, $u.DriverModel, $u.DriverVerDate, $u.LastDeploymentChangeTime)
                }
                break
            } catch { if (-not $sid) { throw } }
        }
        if (-not $found) { Say "  search unavailable" }
    } catch { Say ("  search failed: " + $_.Exception.Message.Split([char]10)[0]) }
}

Head "summary"
Say ("  vendor apps      : {0}" -f @($apps).Count)
Say ("  vendor services  : {0}" -f @($svcs).Count)
Say ("  vendor tasks     : {0}" -f @($tasks).Count)
Say ("  driver packages  : {0} ({1} duplicate groups)" -f $pkgs.Count, @($dupes).Count)
Say ""
Say "  A driver package is never removed automatically. If a duplicate is confirmed stale,"
Say "  remove exactly one by published name:   pnputil /delete-driver oemNN.inf /uninstall"
Say "  Removing the package that a boot-critical device uses leaves the machine unbootable."

$lines | Set-Content -Path $report -Encoding utf8
Write-Host ""
Write-Host "report: $report" -ForegroundColor Cyan
