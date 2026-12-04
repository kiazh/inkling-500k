# GPU job lock: one job on the RX 6700 at a time.
#   pwsh scripts/gpu-lock.ps1 acquire <owner> [command]
#   pwsh scripts/gpu-lock.ps1 release <owner>
#   pwsh scripts/gpu-lock.ps1 status
# Stale if older than 20 min or the recorded PID is gone.
param(
  [Parameter(Mandatory=$true)][ValidateSet('acquire','release','status')][string]$Action,
  [string]$Owner = "anon",
  [string]$Command = ""
)
$lock = Join-Path $PSScriptRoot "..\results\raw\gpu.lock" | Resolve-Path -ErrorAction SilentlyContinue
if (-not $lock) { $lock = Join-Path $PSScriptRoot "..\results\raw\gpu.lock" }
$lock = [System.IO.Path]::GetFullPath($lock)
New-Item -ItemType Directory -Force -Path (Split-Path $lock) | Out-Null

function Read-Lock {
  if (-not (Test-Path $lock)) { return $null }
  try { return (Get-Content $lock -Raw | ConvertFrom-Json) } catch { return $null }
}
function Test-Stale($l) {
  if (-not $l) { return $true }
  $age = (Get-Date) - [datetime]$l.at
  if ($age.TotalMinutes -gt 20) { return $true }
  if ($l.pid -and -not (Get-Process -Id $l.pid -ErrorAction SilentlyContinue)) { return $true }
  return $false
}

switch ($Action) {
  'status' {
    $l = Read-Lock
    if (-not $l) { "free" ; exit 0 }
    $stale = Test-Stale $l
    "owner={0} pid={1} at={2} age={3:N1}m stale={4} cmd={5}" -f $l.owner, $l.pid, $l.at, ((Get-Date) - [datetime]$l.at).TotalMinutes, $stale, $l.cmd
    if ($stale) { "free" } else { "busy" }
    exit 0
  }
  'acquire' {
    $l = Read-Lock
    if ($l -and -not (Test-Stale $l)) {
      "BUSY owner={0} pid={1} age={2:N1}m cmd={3}" -f $l.owner, $l.pid, ((Get-Date) - [datetime]$l.at).TotalMinutes, $l.cmd
      exit 3
    }
    # An orphan is a live model process with no valid lock: the harness crashed and
    # left 5+ GB resident. Each crash used to add another and OOM the box.
    $live = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'serve-500k|prefill-chain|ffn-r4-bench' }
    if ($live) {
      foreach ($p in $live) {
        "swept orphan {0}:{1} ({2:N1} GB)" -f $p.ProcessName, $p.Id, ($p.WorkingSet64/1GB)
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
      }
      Start-Sleep -Seconds 2
    }
    # The 500K store is host-visible Vulkan memory: it consumes COMMIT, not free physical
    # (Windows keeps the rest in standby). Gate on commit headroom instead.
    $os = Get-CimInstance Win32_OperatingSystem
    $commitPct = 100.0 * (($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) / $os.TotalVirtualMemorySize)
    $freeGB = $os.FreePhysicalMemory / 1MB
    if ($commitPct -gt 85) { "BUSY commit={0:N1}% free={1:N1} GB (need <=85%)" -f $commitPct, $freeGB ; exit 3 }
    [pscustomobject]@{ owner=$Owner; pid=$PID; at=(Get-Date).ToString('o'); cmd=$Command } |
      ConvertTo-Json | Set-Content -Path $lock -Encoding utf8
    "ACQUIRED $Owner pid=$PID free={0:N1} GB" -f $freeGB
    exit 0
  }
  'release' {
    $l = Read-Lock
    if ($l -and $l.owner -ne $Owner) { "NOT-OWNER current=$($l.owner)" ; exit 2 }
    Remove-Item $lock -Force -ErrorAction SilentlyContinue
    "RELEASED $Owner"
    exit 0
  }
}


