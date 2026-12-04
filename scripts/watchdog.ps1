# Crash watchdog. Detached, loops forever, logs to results/raw/watchdog.log.
# Rules (act, don't just report):
#   1. >1 GPU model process  -> keep the one the lock names, kill the rest.
#   2. free RAM < 1.5 GB     -> kill GPU processes that do not own the lock.
#   3. free RAM < 0.7 GB     -> kill all GPU model processes (emergency).
#   4. stale lock            -> remove it (age > 20 min or pid gone).
#   5. new harness errors    -> copy the line into the watchdog log.
# Heartbeat every 5 minutes when nothing happens.
param([int]$EverySeconds = 15, [string]$Root = "C:\Users\kiash\inkling-500k")
$ErrorActionPreference = 'Continue'
$log = Join-Path $Root 'results\raw\watchdog.log'
$lock = Join-Path $Root 'results\raw\gpu.lock'
$oclog = "$env:USERPROFILE\.local\share\opencode\log\opencode.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
if ((Test-Path $log) -and ((Get-Item $log).Length -gt 5MB)) { Move-Item $log "$log.1" -Force }
$state = @{ lastOcPos = $(if (Test-Path $oclog) { (Get-Item $oclog).Length } else { 0 }); lastBeat = Get-Date; kills = 0 }

function Say($m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Out-File $log -Append -Encoding utf8 }
function GpuProcs {
  Get-Process -ErrorAction SilentlyContinue |
    Where-Object { ($_.ProcessName -match 'serve-500k|prefill-chain|ffn-r4-bench|llama-server') -or
                   ($false) }
}
function LockOwner {
  if (-not (Test-Path $lock)) { return $null }
  try { Get-Content $lock -Raw | ConvertFrom-Json } catch { return $null }
}
function FreeGB {
  (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
}
function CommitPct {
  $os = Get-CimInstance Win32_OperatingSystem
  100.0 * (($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) / $os.TotalVirtualMemorySize)
}

Say "watchdog start pid=$PID every=${EverySeconds}s"
while ($true) {
  try {
    $free = FreeGB
    $procs = @(GpuProcs)
    $l = LockOwner
    $ownerPid = if ($l) { [int]$l.pid } else { 0 }
    $lockValid = $false
    if ($l) {
      $age = ((Get-Date) - [datetime]$l.at).TotalMinutes
      $alive = [bool](Get-Process -Id $ownerPid -ErrorAction SilentlyContinue)
      $lockValid = ($age -le 20) -and $alive
      if (-not $lockValid) { Remove-Item $lock -Force -ErrorAction SilentlyContinue; Say "lock cleared owner=$($l.owner) pid=$ownerPid age=$([math]::Round($age,1))m alive=$alive" }
    }

    # 1. duplicate model processes - ONLY under real memory pressure. A healthy run
    # legitimately crosses 1 GB during the chain upload; killing it there is a bug.
    if ($procs.Count -gt 1 -and $free -lt 3.0) {
      $keep = if ($lockValid) { $ownerPid } else { ($procs | Sort-Object StartTime | Select-Object -First 1).Id }
      foreach ($p in $procs) {
        if ($p.Id -ne $keep) {
          Say "dup $($p.ProcessName):$($p.Id) ($([math]::Round($p.WorkingSet64/1GB,2)) GB) free=$([math]::Round($free,1)) -> kill, keep $keep"
          Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
          $state.kills++
        }
      }
      Start-Sleep -Seconds 2
      $free = FreeGB
    }

    # 2/3. RAM pressure. Commit charge kills the process before physical RAM does:
    # the V40 QA died at 10.58 GB committed with pages free.
    $commit = CommitPct
    if ($commit -ge 92) {
      foreach ($p in @(GpuProcs)) {
        Say "COMMIT EMERGENCY $([math]::Round($commit,1))% -> kill $($p.ProcessName):$($p.Id)"
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        $state.kills++
      }
      Remove-Item $lock -Force -ErrorAction SilentlyContinue
    } elseif ($commit -ge 85) {
      foreach ($p in @(GpuProcs)) {
        if ($p.Id -ne $ownerPid) {
          Say "COMMIT $([math]::Round($commit,1))% -> kill non-owner $($p.ProcessName):$($p.Id)"
          Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
          $state.kills++
        }
      }
    }
    if ($free -lt 1.5) {
      if ($free -lt 0.7) {
        foreach ($p in @(GpuProcs)) {
          Say "EMERGENCY free=$([math]::Round($free,2)) GB -> kill $($p.ProcessName):$($p.Id)"
          Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
          $state.kills++
        }
        Remove-Item $lock -Force -ErrorAction SilentlyContinue
      } else {
        foreach ($p in @(GpuProcs)) {
          if ($p.Id -ne $ownerPid) {
            Say "LOWRAM free=$([math]::Round($free,2)) GB -> kill non-owner $($p.ProcessName):$($p.Id)"
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            $state.kills++
          }
        }
      }
    }

    # 5. new harness errors
    if (Test-Path $oclog) {
      $f = Get-Item $oclog
      if ($f.Length -lt $state.lastOcPos) { $state.lastOcPos = 0 }
      if ($f.Length -gt $state.lastOcPos) {
        $fs = [System.IO.File]::Open($oclog, 'Open', 'Read', 'ReadWrite')
        try {
          $fs.Seek($state.lastOcPos, 'Begin') | Out-Null
          $sr = New-Object System.IO.StreamReader($fs)
          $new = $sr.ReadToEnd()
          $state.lastOcPos = $fs.Position
        } finally { $fs.Dispose() }
        foreach ($line in ($new -split "`n")) {
          if ($line -match 'level=ERROR|uncaught exception|Failed to drain') {
            Say ("harness: " + $line.Substring(0, [Math]::Min(220, $line.Length)))
          }
        }
      }
    }

    if (((Get-Date) - $state.lastBeat).TotalMinutes -ge 5) {
      Say "beat free=$([math]::Round((FreeGB),1)) GB procs=$($procs.Count) lock=$(if($lockValid){$l.owner}else{'none'}) kills=$($state.kills)"
      $state.lastBeat = Get-Date
    }
  } catch {
    Say "watchdog error: $($_.Exception.Message)"
  }
  Start-Sleep -Seconds $EverySeconds
}





