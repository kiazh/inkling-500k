# unbound-v3-memsample.ps1 - sample llama-quantize memory while it runs.
#
#   powershell -NoProfile -File scripts/unbound-v3-memsample.ps1 -Out results\unbound-v3\quantize-mem.csv
#
# Writes one row every IntervalSec seconds until the process exits. Designed to
# run in a second terminal; it is read-only instrumentation.

param(
    [string]$ProcessName = 'llama-quantize',
    [string]$Out = 'results\unbound-v3\quantize-mem.csv',
    [int]$IntervalSec = 5,
    [int]$WaitStartSec = 120
)

$ErrorActionPreference = 'Stop'
if ([IO.Path]::IsPathRooted($Out)) {
    $Out = [IO.Path]::GetFullPath($Out)
} else {
    $Out = [IO.Path]::GetFullPath((Join-Path (Join-Path $PSScriptRoot '..') $Out))
}
New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
"timestamp,working_set_mib,private_mib,paged_mib,cpu_s,system_free_mib,pagefile_used_mb" |
    Set-Content -Path $Out

$deadline = (Get-Date).AddSeconds($WaitStartSec)
while (-not (Get-Process -Name $ProcessName -ErrorAction SilentlyContinue)) {
    if ((Get-Date) -gt $deadline) { Write-Error "no $ProcessName within $WaitStartSec s"; exit 1 }
    Start-Sleep -Seconds 1
}

while ($true) {
    $p = Get-Process -Name $ProcessName -ErrorAction SilentlyContinue
    if (-not $p) { break }
    $os = Get-CimInstance Win32_OperatingSystem
    $pf = Get-CimInstance Win32_PageFileUsage | Measure-Object -Property CurrentUsage -Sum
    $row = "{0:o},{1:F1},{2:F1},{3:F1},{4:F1},{5:F1},{6:F1}" -f `
        (Get-Date), ($p.WorkingSet64 / 1MB), ($p.PrivateMemorySize64 / 1MB),
        ($p.PagedMemorySize64 / 1MB), $p.CPU,
        ($os.FreePhysicalMemory / 1KB), $pf.Sum
    Add-Content -Path $Out -Value $row
    Start-Sleep -Seconds $IntervalSec
}
Write-Host "wrote $Out"
