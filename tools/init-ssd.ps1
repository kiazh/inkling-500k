# Initialise the spare NVMe and optionally move the model files onto it.
#
# The target is identified by disk number AND validated: it must be RAW, must not be the boot disk,
# must not be a system disk, and must be at least 100 GB. Any failed check aborts before a write.
#
#   pwsh -File tools\init-ssd.ps1                      # dry run
#   pwsh -File tools\init-ssd.ps1 -Apply                # elevated: GPT + partition + NTFS
#   pwsh -File tools\init-ssd.ps1 -Apply -MoveModels    # also relocate models/ and junction it
param(
    [switch]$Apply,
    [switch]$MoveModels,
    [int]$DiskNumber = 0,
    [string]$DriveLetter = 'E'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$models = Join-Path $root 'models'

function Say($s) { Write-Host $s }

Say "=== target disk $DiskNumber ==="
$d = Get-Disk -Number $DiskNumber -ErrorAction Stop
Say ("  {0}  {1} GB  style={2}  boot={3}  system={4}  bus={5}" -f `
     $d.FriendlyName, [math]::Round($d.Size/1GB,0), $d.PartitionStyle, $d.IsBoot, $d.IsSystem, $d.BusType)

$fail = @()
if ($d.IsBoot)           { $fail += 'it is the boot disk' }
if ($d.IsSystem)         { $fail += 'it is a system disk' }
if ($d.PartitionStyle -ne 'RAW') { $fail += "it already has a partition table ($($d.PartitionStyle))" }
if ($d.Size -lt 100GB)   { $fail += 'it is smaller than 100 GB' }
if ($fail.Count) {
    Say ("ABORT: " + ($fail -join '; '))
    exit 2
}
Say "  checks passed: RAW, non-boot, non-system, large enough"

if (Get-Volume -DriveLetter $DriveLetter -ErrorAction SilentlyContinue) {
    Say "ABORT: drive letter $DriveLetter is already in use"
    exit 2
}

if (-not $Apply) {
    Say ""
    Say "Plan:"
    Say "  1. Initialize-Disk -Number $DiskNumber -PartitionStyle GPT"
    Say "  2. New-Partition  -UseMaximumSize -DriveLetter $DriveLetter"
    Say "  3. Format-Volume  NTFS, label SSD500"
    if ($MoveModels) {
        Say "  4. move $models -> ${DriveLetter}:\models, then junction it back"
    }
    Say ""
    Say "Dry run. Re-run with -Apply in an elevated shell." -ForegroundColor Yellow
    exit 0
}

Say ""
Say "initialising..."
Initialize-Disk -Number $DiskNumber -PartitionStyle GPT -ErrorAction Stop | Out-Null
New-Partition -DiskNumber $DiskNumber -UseMaximumSize -DriveLetter $DriveLetter -ErrorAction Stop | Out-Null
Format-Volume -DriveLetter $DriveLetter -FileSystem NTFS -NewFileSystemLabel 'SSD500' -Confirm:$false -ErrorAction Stop | Out-Null
$v = Get-Volume -DriveLetter $DriveLetter
Say ("  {0}:  {1} GB  {2}  free {3} GB" -f $v.DriveLetter, [math]::Round($v.Size/1GB,0), $v.FileSystem, [math]::Round($v.SizeRemaining/1GB,0))

if ($MoveModels) {
    if (-not (Test-Path $models)) {
        Say "  models/ not found, skipping move"
    } else {
        $item = Get-Item $models
        if ($item.LinkType -eq 'Junction') {
            Say "  models/ is already a junction to $($item.Target), skipping"
        } else {
            $dest = "${DriveLetter}:\models"
            Say "  moving models -> $dest (this takes a while for ~49 GB)"
            New-Item -ItemType Directory -Path $dest -Force | Out-Null
            robocopy $models $dest /MOVE /E /NFL /NDL /NJH /NJS /R:1 /W:1 | Out-Null
            if (Test-Path $models) { Remove-Item $models -Recurse -Force -ErrorAction SilentlyContinue }
            New-Item -ItemType Junction -Path $models -Target $dest | Out-Null
            Say ("  junction: {0} -> {1}" -f $models, $dest)
        }
    }
}

Say ""
Say "=== volumes now ==="
Get-Volume | Where-Object DriveLetter |
    Select-Object DriveLetter, FileSystemLabel, FileSystem,
                  @{n='SizeGB';e={[math]::Round($_.Size/1GB,0)}},
                  @{n='FreeGB';e={[math]::Round($_.SizeRemaining/1GB,0)}} |
    Format-Table -AutoSize | Out-String | Write-Host
