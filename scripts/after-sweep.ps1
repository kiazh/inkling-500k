# after-sweep: wait for the co-tenant's mixture sweep, then run the held-out
# 500K evaluation chain in one uninterrupted block:
#   1. dump-fit-500k (k01..k10 queries at 500K, disjoint from the gate)
#   2. sel-frac-sweep (error vs union on 4 held-out answer queries)
#   3. qa-500k-ab at the smallest frac meeting mean <=4.5% and worst <=6.0%
#      (dense >=18/20; sel >=18/20 and within 2)
#
# It waits for the sweep's driver log to say "sweep complete" or for its
# process to disappear. It never kills a co-tenant.
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$SweepLog = Join-Path $Root 'results\raw\sel-fit\mixture\sweep-driver.log'
$ChainLog = Join-Path $Root 'results\raw\after-sweep.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $ChainLog -Value $l; Write-Host $l }
function SweepAlive { @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'sel-mixture-sweep' }).Count -gt 0 }
New-Item -ItemType Directory -Force -Path (Split-Path $ChainLog) | Out-Null
Log 'chain start: waiting for the mixture sweep'
$ok = $false
for ($i = 0; $i -lt 180; $i++) {
    $done = (Test-Path $SweepLog) -and (Select-String -Path $SweepLog -Pattern 'sweep complete' -Quiet)
    if ($done -or -not (SweepAlive)) { $ok = $true; break }
    if ($i % 6 -eq 0) { Log '  sweep still running' }
    Start-Sleep -Seconds 20
}
if (-not $ok) { Log 'STOP: sweep did not finish in 60 min'; exit 1 }
Log 'sweep finished; starting the 500K chain'

# P3 Gate 2 first: the bit-exact seq GEMV must hold 10/10 before it can be
# considered for the default. Gate 1 (312/312 bit-exact) already passed.
$env:INKLING_M1_SEQ = '1'
& pwsh -NoProfile -File (Join-Path $Root 'scripts\bisect-qa.ps1') -Worktree 'C:\Users\kiash\inkling-500k-wt\m1seq' -Tag 'm1seq-qa'
Log "m1seq gate2 exit $LASTEXITCODE (0 = 10/10)"
Remove-Item Env:INKLING_M1_SEQ -ErrorAction SilentlyContinue

$Dump = Join-Path $Root 'results\raw\sel-fit\qdump-500k-k.bin'
& pwsh -NoProfile -File (Join-Path $Root 'scripts\dump-fit-500k.ps1')
if ($LASTEXITCODE -ne 0) { Log 'STOP: dump-fit failed'; exit 1 }

& pwsh -NoProfile -File (Join-Path $Root 'scripts\sel-frac-sweep.ps1') -Qdump $Dump
Log "frac sweep exit $LASTEXITCODE"

# choose the smallest frac with n=4, mean <=4.5, worst <=6.0
$jsonl = Join-Path $Root 'results\raw\sel-mix\frac\results.jsonl'
$best = $null
if (Test-Path $jsonl) {
    $rows = Get-Content $jsonl | Where-Object { $_.Trim() } | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} } | Where-Object { $null -ne $_.err }
    $byFrac = $rows | Group-Object frac
    foreach ($g in ($byFrac | Sort-Object { [double]$_.Name })) {
        if ($g.Count -lt 4) { Log "frac $($g.Name): only $($g.Count)/4 rows"; continue }
        $errs = @($g.Group | ForEach-Object { [double]$_.err })
        $mean = ($errs | Measure-Object -Average).Average
        $worst = ($errs | Measure-Object -Maximum).Maximum
        Log ("frac {0}: mean {1:N3}% worst {2:N3}% n={3}" -f $g.Name, $mean, $worst, $g.Count)
        if ($null -eq $best -and $mean -le 4.5 -and $worst -le 6.0) { $best = [double]$g.Name }
    }
}
if ($null -eq $best) { Log 'STOP: no frac meets mean<=4.5 and worst<=6.0; --sel-gpu stays off'; exit 0 }
Log "chosen frac $best; running the 500K gate"

& pwsh -NoProfile -File (Join-Path $Root 'scripts\qa-500k-ab.ps1') -Qdump $Dump -SelFrac $best -Seeds '11400714819323198485'
Log "qa exit $LASTEXITCODE"
Log 'chain complete'
