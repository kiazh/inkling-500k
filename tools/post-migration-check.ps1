# Verify the environment after moving this SSD to new hardware.
#
#   pwsh -File tools\post-migration-check.ps1            # checks only
#   pwsh -File tools\post-migration-check.ps1 -Bench     # also starts the server and measures decode
#
# Run this first thing after the machine boots. It answers the questions that actually break a
# hardware swap: did the GPU survive, is the model intact, did Tailscale keep its address, is the
# remote path still open, and is the thread count still right for the new CPU.
param([switch]$Bench)

$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$fails = 0
function Ok($m)   { Write-Host "  OK   $m" -ForegroundColor Green }
function Bad($m)  { Write-Host "  FAIL $m" -ForegroundColor Red; $script:fails++ }
function Warn($m) { Write-Host "  WARN $m" -ForegroundColor Yellow }
function Info($m) { Write-Host "  ..   $m" -ForegroundColor Gray }

Write-Host "`n== platform ==" -ForegroundColor Cyan
$os  = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor
$cs  = Get-CimInstance Win32_ComputerSystem
Info ("$($os.Caption) build $($os.BuildNumber)")
Info ("$($cpu.Name.Trim())  $($cpu.NumberOfCores)C/$($cpu.NumberOfLogicalProcessors)T")
Info ("$($cs.Manufacturer) $($cs.Model)")
Info ("RAM " + [math]::Round($cs.TotalPhysicalMemory/1GB,1) + " GB")
$cores = $cpu.NumberOfCores
$launcher = Join-Path $root 'tools\qwen-serve.ps1'
$t = (Select-String -Path $launcher -Pattern '\[int\]\$Threads = (\d+)' | Select-Object -First 1)
if ($t) {
    $cur = [int]$t.Matches[0].Groups[1].Value
    if ($cur -eq $cores) { Ok "launcher threads = $cur (matches physical cores)" }
    else { Warn "launcher threads = $cur but this CPU has $cores physical cores; for prefill use -t $cores (-ub 128) or keep -t $cur if decode is the priority" }
}

Write-Host "`n== license ==" -ForegroundColor Cyan
$lic = Get-CimInstance SoftwareLicensingProduct -Filter "PartialProductKey IS NOT NULL AND Name LIKE 'Windows%'" |
       Select-Object -First 1
if ($lic.LicenseStatus -eq 1) { Ok ("activated, " + ($lic.Description -replace '.*,\s*', '')) }
else {
    Bad "not activated (status $($lic.LicenseStatus)) - run: Settings > System > Activation > Troubleshoot"
    Info "choose 'I changed hardware on this device recently' and pick this PC"
}

Write-Host "`n== disk / boot ==" -ForegroundColor Cyan
$fw = try { (Get-ComputerInfo -Property BiosFirmwareType -ErrorAction Stop).BiosFirmwareType } catch { '' }
if (-not $fw) {
    $fw = if ((Get-Disk | Where-Object IsBoot).PartitionStyle -eq 'GPT') { 'Uefi (inferred from GPT boot disk)' } else { 'Legacy (inferred)' }
}
if ("$fw" -match 'Uefi') { Ok "firmware = $fw" } else { Warn "firmware = $fw; this install was made for UEFI - enable UEFI boot and disable CSM" }
$sys = $env:SystemDrive
$free = [math]::Round((Get-PSDrive ($sys.TrimEnd(':'))).Free/1GB,1)
if ($free -gt 60) { Ok "free space on $sys = $free GB" } else { Warn "free space on $sys = $free GB (models and rebuilds need room)" }

Write-Host "`n== GPU / Vulkan ==" -ForegroundColor Cyan
$gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch 'Basic|Remote' }
if ($gpu) { foreach ($g in $gpu) { Info ("$($g.Name)  driver $($g.DriverVersion)") } } else { Bad "no display adapter detected" }
if ($gpu -and ($gpu.Name -match 'Radeon|AMD')) { Ok "AMD GPU present" } else { Warn "AMD GPU not seen - install Adrenalin before benchmarking" }
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
if (Test-Path $srv) { Ok "llama-server exists (no rebuild needed after a CPU swap)" } else { Bad "missing $srv - rebuild with tools\build-qwen4-llama.ps1" }

Write-Host "`n== models ==" -ForegroundColor Cyan
$m = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-IQ1S-norm208.gguf'
if (Test-Path $m) {
    $sz = [math]::Round((Get-Item $m).Length/1GB,2)
    if ($sz -gt 18) { Ok "norm208 present, $sz GB" } else { Bad "norm208 is $sz GB - truncated copy" }
} else { Bad "norm208 missing" }
$eng = Join-Path $root 'models\qwen4\iq1s\Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf'
if (Test-Path $eng) { Ok "engram shard present" } else { Warn "engram shard missing (needed to re-prune, not to serve)" }

Write-Host "`n== remote access ==" -ForegroundColor Cyan
$ts = 'C:\Program Files\Tailscale\tailscale.exe'
if (Test-Path $ts) {
    $ip = (& $ts ip -4 2>$null | Select-Object -First 1)
    if ($ip) { Ok "tailscale up at $ip" } else { Bad "tailscale installed but not connected - sign in" }
    $st = (& $ts status 2>$null | Select-String 'macbook' | Select-Object -First 1)
    if ($st) { Info $st.Line.Trim() } else { Warn "MacBook not visible on the tailnet right now" }
} else { Warn "tailscale not installed" }
$key = Join-Path $root '.secrets\qwen-api-key.txt'
if (Test-Path $key) {
    $klen = (Get-Content $key -Raw).Trim().Length
    Ok "api key file present ($klen chars)"
} else { Bad "api key missing - remote clients will get 401" }
$rule = Get-NetFirewallRule -DisplayName 'qwen llama-server (tailnet)' -ErrorAction SilentlyContinue
if ($rule) {
    $act = @($rule | Select-Object -ExpandProperty Action) -join ','
    $rem = @($rule | Get-NetFirewallAddressFilter | Select-Object -ExpandProperty RemoteAddress) -join ','
    Ok "firewall rule present (action=$act remote=$rem)"
}
else { Warn "firewall rule missing or needs elevation to read - re-add if the Mac times out" }

if ($Bench) {
    Write-Host "`n== decode benchmark ==" -ForegroundColor Cyan
    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Seconds 3
    & $launcher -Bind 127.0.0.1 -ApiKey (Get-Content $key -Raw).Trim()
    $ok = $false
    for ($i = 0; $i -lt 120; $i++) {
        Start-Sleep -Seconds 3
        try { if ((Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3).status -eq 'ok') { $ok = $true; break } } catch {}
    }
    if (-not $ok) { Bad "server did not come up - check results\raw\qwen\serve.log.err" }
    else {
        $b = @{ prompt = 'Explain how a Kalman filter works.'; n_predict = 64; temperature = 0 } | ConvertTo-Json
        $null = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 900
        $r = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 900
        $tps = [math]::Round($r.timings.predicted_per_second, 1)
        Info "decode $tps tok/s at 250K allocation (was 43.9-46.9 on the i7-8700)"
        if ($tps -gt 35) { Ok "GPU path healthy" } else { Bad "decode collapsed - check that the 11th-gen board has Intel VMD disabled and the GPU in the top PCIe slot" }
    }
}

Write-Host ""
if ($fails -eq 0) { Write-Host "All checks passed." -ForegroundColor Green }
else { Write-Host "$fails check(s) need attention." -ForegroundColor Yellow }
Write-Host "Docs: docs\remote-access.md" -ForegroundColor Gray
exit $fails
