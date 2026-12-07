# Is decode bound by expert paging from disk, or by CPU compute?
# Measures the llama-server process IO read bytes across a fixed decode run.
# 277 MiB/token of expert reads => ~3.4 GB/s at 12.3 tok/s if SSD-bound.
param([int]$Ctx = 262144, [int]$N = 48, [string]$Tag = 'io1')
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$log = Join-Path $root 'results\raw\qwen\io.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
function Stop-Srv { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 3 }

Note "=== disk ==="
Get-PhysicalDisk | Select-Object FriendlyName,MediaType,@{n='GB';e={[math]::Round($_.Size/1GB)}},BusType | Format-Table -AutoSize | Out-String | ForEach-Object { Note $_ }

$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'
Stop-Srv
$a = @('-m', $model, '-ngl', '99', '-ot', 'exps=CPU', '-ot', 'per_layer_token_embd=CPU',
    '--fit', 'off', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-np', '1', '-t', '6',
    '-ub', '512', '-b', '2048', '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx")
$p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root 'results\raw\qwen\io-server.log') -RedirectStandardError (Join-Path $root 'results\raw\qwen\io-server.log.err')
for ($i = 0; $i -lt 120; $i++) { Start-Sleep -Seconds 2; if ($p.HasExited) { break }; try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { break } } catch {} }
Note "pid=$($p.Id) ready"

function ProcIO($procId) {
    $x = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if (-not $x) { return 0 }
    return [double]$x.ReadTransferCount  # bytes read, cumulative
}

$prompt = 'Describe the water cycle in detail.'
function Gen($n) {
    $body = @{ prompt = $prompt; n_predict = $n; temperature = 0; cache_prompt = $false } | ConvertTo-Json
    return Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -TimeoutSec 1800 -ContentType 'application/json' -Body $body
}

# warm 1
$null = Gen 16
$r0 = ProcIO $p.Id
$sw = [Diagnostics.Stopwatch]::StartNew()
$res = Gen $N
$sw.Stop()
$r1 = ProcIO $p.Id

$t = $res.timings
$bytes = $r1 - $r0
$secs = $t.predicted_ms / 1000.0
$perTok = $bytes / [math]::Max($t.predicted_n, 1)
Note ("decoded $($t.predicted_n) tok in $([math]::Round($secs,2)) s = $([math]::Round($t.predicted_per_second,2)) tok/s")
Note ("process read $([math]::Round($bytes/1MB,1)) MiB total = $([math]::Round($perTok/1MB,2)) MiB/token")
Note ("implied disk throughput during decode: $([math]::Round($bytes/1MB/$secs,1)) MiB/s")
Note ("expert-bytes model predicts 277 MiB/token if all experts come from disk")

# also: what does the OS think the disk is doing
try {
    $c = Get-Counter '\PhysicalDisk(_Total)\Disk Read Bytes/sec' -SampleInterval 1 -MaxSamples 3 -ErrorAction Stop
    $avg = ($c.CounterSamples | Measure-Object CookedValue -Average).Average
    Note ("physical disk read avg over 3s: $([math]::Round($avg/1MB,1)) MiB/s")
} catch { Note "perf counter unavailable" }

Note 'DONE'
Stop-Srv
