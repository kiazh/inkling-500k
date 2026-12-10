# Tune the Wi-Fi adapter for throughput and for staying reachable over a remote session.
#
# WARNING: this changes settings on the adapter you are probably connected through. Applying it
# drops the link for a few seconds. If you are on Parsec over Wi-Fi, run it with Ethernet plugged
# in, or run it from the machine itself, otherwise you can lose the session with no way back in.
#
#   pwsh -File tools/tune-wifi.ps1                  # dry run, prints planned changes
#   pwsh -File tools\tune-wifi.ps1 -Apply           # elevated
#   pwsh -File tools\tune-wifi.ps1 -Apply -Adapter "Wi-Fi 3"
param(
    [switch]$Apply,
    [string]$Adapter = ''
)

$ErrorActionPreference = 'Continue'

if (-not $Adapter) {
    $up = Get-NetAdapter -Physical | Where-Object { $_.Status -eq 'Up' -and $_.InterfaceDescription -match 'Wi-Fi|Wireless' } | Select-Object -First 1
    if (-not $up) { Write-Host "no wireless adapter is up"; exit 2 }
    $Adapter = $up.Name
}

$elevated = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
Write-Host "adapter : $Adapter"
Write-Host "elevated: $elevated   apply: $Apply"

# Each entry: registry keyword, target display value, why.
# Values are chosen from the adapter's own ValidDisplayValues so the driver accepts them.
$plan = @(
    @{ k = 'RoamingPreferredBandType'; v = '5. Prefer 5GHz + 6GHz band'; why = '2.4GHz is why you see 108 Mbps; 5/6GHz gives multi-hundred Mbps' },
    @{ k = 'MIMOPowerSaveMode';        v = 'No SMPS';                    why = 'auto SMPS idles spatial streams, cutting throughput between requests' },
    @{ k = 'ThroughputBoosterEnabled'; v = 'Enabled';                    why = 'lets the driver pack more airtime per service period' },
    @{ k = 'RoamAggressiveness';       v = '1. Lowest';                  why = 'stops the client hopping APs mid-request' },
    @{ k = 'EnableChLoad4ApSelection'; v = 'Enabled';                    why = 'prefers a less congested AP when several are visible' }
)

Write-Host ""
Write-Host "=== planned changes ==="
foreach ($p in $plan) {
    $cur = Get-NetAdapterAdvancedProperty -Name $Adapter -RegistryKeyword $p.k -ErrorAction SilentlyContinue
    if (-not $cur) { Write-Host ("  {0,-34} not exposed by this driver - skipped" -f $p.k); continue }
    if ($cur.DisplayValue -eq $p.v) {
        Write-Host ("  {0,-34} already '{1}'" -f $cur.DisplayName, $p.v)
        continue
    }
    Write-Host ("  {0,-34} '{1}' -> '{2}'" -f $cur.DisplayName, $cur.DisplayValue, $p.v)
    Write-Host ("     why: " + $p.why)
    if ($Apply) {
        try {
            Set-NetAdapterAdvancedProperty -Name $Adapter -RegistryKeyword $p.k -DisplayValue $p.v -ErrorAction Stop
            Write-Host "     applied"
        } catch {
            Write-Host ("     FAILED: " + $_.Exception.Message.Split([char]10)[0])
        }
    }
}

Write-Host ""
Write-Host "=== power management ==="
# Two separate things: do not power the radio down to save power, and do not let Windows turn the
# device off at all. Either one is enough to make a remote machine unreachable.
try {
    $pm = Get-NetAdapterPowerManagement -Name $Adapter -ErrorAction Stop
    Write-Host ("  DeviceSleepOnDisconnect = " + $pm.DeviceSleepOnDisconnect)
    if ($Apply) {
        Set-NetAdapterPowerManagement -Name $Adapter -DeviceSleepOnDisconnect Disabled -ErrorAction Stop
        Write-Host "  DeviceSleepOnDisconnect -> Disabled"
    }
} catch {
    Write-Host ("  power management not queryable: " + $_.Exception.Message.Split([char]10)[0])
}

# PnPCapabilities 24 = do not allow the OS to power this device down.
try {
    $key = "HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e972-e325-11ce-bfc1-08002be10318}"
    $inst = Get-NetAdapter -Name $Adapter | Select-Object -ExpandProperty DeviceID
    $sub  = Get-ChildItem $key -ErrorAction Stop | Where-Object { (Get-ItemProperty $_.PSPath).NetCfgInstanceId -eq $inst }
    if ($sub) {
        $cur = (Get-ItemProperty $sub.PSPath).PnPCapabilities
        Write-Host ("  PnPCapabilities = " + $cur + " (24 = OS may not turn the device off)")
        if ($Apply -and $cur -ne 24) {
            Set-ItemProperty -Path $sub.PSPath -Name PnPCapabilities -Value 24 -Type DWord
            Write-Host "  PnPCapabilities -> 24 (takes effect after the adapter restarts)"
        }
    }
} catch {
    Write-Host ("  PnPCapabilities not set: " + $_.Exception.Message.Split([char]10)[0])
}

Write-Host ""
Write-Host "=== current link (needs elevation + Location permission) ==="
netsh wlan show interfaces 2>&1 | Where-Object { $_ -match 'SSID|Band|Channel|Receive rate|Transmit rate|Signal|Radio type' } | ForEach-Object { "  " + $_.Trim() }

if (-not $Apply) {
    Write-Host ""
    Write-Host "Dry run. Re-run with -Apply in an elevated shell to make these changes." -ForegroundColor Yellow
}
