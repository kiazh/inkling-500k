# Install the ASUS/Intel driver packages for the seven devices left without a driver.
#
# Each INF here was chosen because it literally lists the device's hardware ID, not because of the
# package it came in. The chipset bundle alone carries 404 INFs across every OS variant, so
# staging all of them would add a lot of noise; these five are the only ones that claim the devices.
$ErrorActionPreference = 'Continue'
$dir = 'C:\Users\kiash\AppData\Local\Temp\opencode\asus'
$log = 'C:\Users\kiash\AppData\Local\Temp\opencode\asus-install.txt'
Start-Transcript -Path $log -Force | Out-Null

$infs = @(
    @{ dev = 'SMBus + SPI (43A3/43A4)';     inf = "$dir\chipset\DriverFiles\production\Windows10-x64\TigerLakePCH-HSystem.inf" },
    @{ dev = 'MEI (43E0)';                  inf = "$dir\mei_new\Drivers\MEI\win10\heci.inf" },
    @{ dev = 'I2C (43E8/43E9)';             inf = "$dir\serialio\production\Windows10-x64\0\Drivers\WU\iaLPSS2_I2C_TGL.inf" },
    @{ dev = 'GPIO (INT34C6)';              inf = "$dir\serialio\production\Windows10-x64\0\Drivers\WU\iaLPSS2_GPIO2_TGL.inf" },
    @{ dev = 'Thunderbolt (1137)';          inf = "$dir\tb4\TbtHostController.inf" }
)

foreach ($e in $infs) {
    if (-not (Test-Path $e.inf)) { Write-Host ("MISSING  " + $e.inf); continue }
    Write-Host ("=== " + $e.dev + " :: " + (Split-Path $e.inf -Leaf))
    $out = & pnputil /add-driver $e.inf /install 2>&1
    $code = $LASTEXITCODE
    foreach ($l in $out) { Write-Host ("   " + $l) }
    Write-Host ("   exit " + $code)
}

Write-Host "=== remaining devices without a driver ==="
$bad = Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.Status -eq 'Error' }
if (-not $bad) { Write-Host "  NONE" } else { $bad | ForEach-Object { Write-Host ("  " + $_.FriendlyName + "  " + $_.InstanceId) } }
Stop-Transcript | Out-Null
