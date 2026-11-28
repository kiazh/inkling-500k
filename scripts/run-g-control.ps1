param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Fixture,
    [int]$Ctx = 4608,
    [int]$Ncmoe = 6,
    [int]$NPredict = 128,
    [int]$UBatch = 256,
    [int]$Threads = 8,
    [int]$ThreadsBatch = 8,
    [int]$Port = 8094,
    [int]$DeadlineMinutes = 120,
    [int]$WaitForGpuSeconds = 0,
    [switch]$CacheRam0,
    [switch]$ExplicitParallel,
    [switch]$OtOuter,
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'

# One GPU job at a time. Wait for a free GPU if asked, then start.
$gpuDeadline = (Get-Date).AddSeconds($WaitForGpuSeconds)
while ($true) {
    $busy = Get-Process -Name llama-server, vk-bench -ErrorAction SilentlyContinue
    if (-not $busy) { break }
    if ((Get-Date) -ge $gpuDeadline) {
        throw "refusing to start: another GPU benchmark process is running: $($busy.Id -join ',')"
    }
    Start-Sleep -Seconds 3
}

$root = Split-Path $PSScriptRoot -Parent
$serverExe = Join-Path $root 'build\b12810-vulkan\llama-server.exe'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$promptPath = Join-Path $root "fixtures\$Fixture"
$logDir = Join-Path $root "results\raw\$Tag"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stdoutPath = Join-Path $logDir 'stdout.log'
$stderrPath = Join-Path $logDir 'stderr.log'
$ssePath = Join-Path $logDir 'sse.tsv'
$loadPath = Join-Path $logDir 'load.txt'
$countersPath = Join-Path $logDir 'counters.csv'
$donePath = Join-Path $logDir 'done.txt'
$failedPath = Join-Path $logDir 'failed.txt'
$argvPath = Join-Path $logDir 'argv.txt'
Remove-Item $donePath, $failedPath -ErrorAction SilentlyContinue

function Write-Status([string]$path, [string[]]$lines) {
    $lines | Set-Content -Path $path
}

$args = @(
    '-m', $model,
    '-c', "$Ctx", '-ngl', '99', '-fa', 'on',
    '-ctk', 'q4_0', '-ctv', 'q4_0',
    '-b', '2048', '-ub', "$UBatch",
    '--no-context-shift', '--jinja', '--metrics', '--slots',
    '--ctx-checkpoints', '0',
    '-t', "$Threads", '-tb', "$ThreadsBatch",
    '-lv', '4',
    '--host', '127.0.0.1', '--port', "$Port"
)
if ($ExplicitParallel) { $args += @('--parallel', '1') } else { $args += @('-np', '1') }
if ($Ncmoe -ge 0) { $args += @('--n-cpu-moe', "$Ncmoe") }
if ($CacheRam0) { $args += @('--cache-ram', '0') }
if ($OtOuter) {
    # Core layers 6-17 stay on Vulkan0. The 1x-read prelude (0-5) and postlude
    # (18-23) experts go to the CPU, so the 3x-read core never leaves VRAM.
    $ot = 'blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
    $args += @('-ot', $ot)
}
foreach ($a in $ExtraArgs) { $args += $a }

$args | Set-Content $argvPath
$pf0 = (Get-CimInstance Win32_PageFileUsage).CurrentUsage
Write-Status $loadPath @(
    "tag=$Tag",
    "pf_before_MiB=$pf0",
    "ctx=$Ctx",
    "n_cpu_moe=$Ncmoe",
    "cache_ram0=$($CacheRam0.IsPresent)",
    "explicit_parallel=$($ExplicitParallel.IsPresent)",
    "ot_outer=$($OtOuter.IsPresent)",
    "ubatch=$UBatch",
    "threads=$Threads",
    "threads_batch=$ThreadsBatch"
)

$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'
$srv = Start-Process $serverExe -ArgumentList $args -NoNewWindow -PassThru `
    -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
$srv.Id | Set-Content (Join-Path $logDir 'server.pid')

# Track any second GPU process that appears during this run. The run is only
# valid for comparison if no other llama-server/vk-bench overlaps it.
$monitorPath = Join-Path $logDir 'gpu-monitor.txt'
"max_servers=1`nvk_bench_seen=0" | Set-Content $monitorPath
$mon = Start-Job -ScriptBlock {
    param($Path)
    $max = 1
    while ($true) {
        $n = @(Get-Process -Name llama-server -ErrorAction SilentlyContinue).Count
        if ($n -gt $max) {
            $max = $n
            "max_servers=$max" | Set-Content $Path
        }
        if (@(Get-Process -Name vk-bench -ErrorAction SilentlyContinue).Count -gt 0) {
            "vk_bench_seen=1" | Add-Content $Path
        }
        Start-Sleep -Seconds 3
    }
} -ArgumentList $monitorPath

$counters = @(
    '\Process(llama-server)\Working Set',
    '\Process(llama-server)\Private Bytes',
    '\Process(llama-server)\Page File Bytes',
    '\Process(llama-server)\Page File Bytes Peak',
    '\GPU Process Memory(*)\Dedicated Usage',
    '\GPU Process Memory(*)\Shared Usage',
    '\GPU Process Memory(*)\Local Usage',
    '\GPU Process Memory(*)\Non Local Usage',
    '\GPU Adapter Memory(*)\Dedicated Usage',
    '\GPU Adapter Memory(*)\Shared Usage',
    '\Memory\Available Bytes',
    '\Memory\Committed Bytes',
    '\Paging File(_Total)\% Usage'
)
Remove-Item $countersPath -ErrorAction SilentlyContinue
$tpArgs = @($counters | ForEach-Object { '"' + $_ + '"' }) + @('-sc', '100000', '-si', '2', '-f', 'CSV', '-o', $countersPath)
$tp = Start-Process typeperf -ArgumentList $tpArgs -NoNewWindow -PassThru

$swLoad = [Diagnostics.Stopwatch]::StartNew()
$ready = $false
while (-not $ready -and $swLoad.Elapsed.TotalMinutes -lt 10) {
    Start-Sleep -Milliseconds 500
    if ($srv.HasExited) { break }
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3
        if ($h.status -eq 'ok') { $ready = $true }
    } catch { }
}

try {
    if (-not $ready) { throw 'server did not become healthy' }
    "ready=True load_s=$([math]::Round($swLoad.Elapsed.TotalSeconds, 2))" | Add-Content $loadPath

    $prompt = Get-Content $promptPath -Raw
    $tpl = Invoke-RestMethod "http://127.0.0.1:$Port/apply-template" -Method Post `
        -ContentType 'application/json' `
        -Body (@{ messages = @(@{ role = 'user'; content = $prompt }) } | ConvertTo-Json -Depth 5 -Compress) `
        -TimeoutSec 600
    $tok = Invoke-RestMethod "http://127.0.0.1:$Port/tokenize" -Method Post `
        -ContentType 'application/json' `
        -Body (@{ content = $tpl.prompt; add_special = $false; parse_special = $true } | ConvertTo-Json -Compress) `
        -TimeoutSec 600
    "expected_tokens=$($tok.tokens.Count)" | Add-Content $loadPath

    $body = @{
        prompt = $tpl.prompt; n_predict = $NPredict
        temperature = 0.0; top_k = 0; top_p = 1.0; min_p = 0.0
        seed = 42; stream = $true; cache_prompt = $false
        timings_per_token = $true; return_progress = $true; ignore_eos = $true
    } | ConvertTo-Json -Depth 5 -Compress

    $client = [Net.Http.HttpClient]::new()
    $client.Timeout = [TimeSpan]::FromMinutes($DeadlineMinutes)
    $req = [Net.Http.HttpRequestMessage]::new('POST', "http://127.0.0.1:$Port/completion")
    $req.Content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
    $swReq = [Diagnostics.Stopwatch]::StartNew()
    $resp = $client.SendAsync($req, [Net.Http.HttpCompletionOption]::ResponseHeadersRead).Result
    $reader = [IO.StreamReader]::new($resp.Content.ReadAsStreamAsync().Result)
    $writer = [IO.StreamWriter]::new($ssePath, $false, [Text.UTF8Encoding]::new($false))
    $writer.AutoFlush = $true
    while (($line = $reader.ReadLine()) -ne $null) {
        if ($line.StartsWith('data: ')) {
            $writer.WriteLine(('{0:F3}' -f $swReq.Elapsed.TotalSeconds) + "`t" + $line.Substring(6))
        }
    }
    $writer.Close()
    $pf1 = (Get-CimInstance Win32_PageFileUsage).CurrentUsage
    "pf_after_MiB=$pf1 request_s=$([math]::Round($swReq.Elapsed.TotalSeconds, 2))" | Add-Content $loadPath

    $last = Get-Content $ssePath -Tail 1
    $json = $last.Substring($last.IndexOf('{')) | ConvertFrom-Json
    if (-not $json.timings -or -not $json.timings.prompt_n -or -not $json.stop) {
        $err = if ($json.error) { $json.error.message } else { 'stream ended without final timings' }
        throw "completion did not finish: $err"
    }
    if ($json.truncated) { throw 'completion was truncated' }
    $summary = @(
        "status=complete",
        "cache_n=$($json.timings.cache_n)",
        "prompt_n=$($json.timings.prompt_n)",
        "prompt_s=$([math]::Round($json.timings.prompt_ms / 1000, 2))",
        "prompt_tok_s=$([math]::Round($json.timings.prompt_per_second, 2))",
        "predicted_n=$($json.timings.predicted_n)",
        "decode_s=$([math]::Round($json.timings.predicted_ms / 1000, 2))",
        "decode_tok_s=$([math]::Round($json.timings.predicted_per_second, 2))",
        "truncated=$($json.truncated)"
    )
    Write-Status $donePath $summary
} catch {
    Write-Status $failedPath @("status=failed", "error=$($_.Exception.Message)", "at=$((Get-Date).ToString('o'))")
} finally {
    try { Stop-Process -Id $srv.Id -ErrorAction SilentlyContinue } catch { }
    try { Wait-Process -Id $srv.Id -Timeout 15 -ErrorAction SilentlyContinue } catch { }
    $still = Get-Process -Id $srv.Id -ErrorAction SilentlyContinue
    if ($still) { try { Stop-Process -Id $srv.Id -Force } catch { } }
    "server_stop_forced=$([bool]$still)" | Add-Content $loadPath
    Stop-Job $mon -ErrorAction SilentlyContinue
    Remove-Job $mon -Force -ErrorAction SilentlyContinue
    $monLines = Get-Content $monitorPath -ErrorAction SilentlyContinue
    $maxServers = 1
    foreach ($line in $monLines) {
        if ($line -match 'max_servers=(\d+)') { $maxServers = [int]$Matches[1] }
    }
    $vkSeen = [bool]($monLines | Select-String 'vk_bench_seen=1')
    $contended = ($maxServers -gt 1) -or $vkSeen
    "max_servers=$maxServers" | Add-Content $loadPath
    "contended=$contended" | Add-Content $loadPath
    if (Test-Path $donePath) { "contended=$contended" | Add-Content $donePath }
    try { Stop-Process -Id $tp.Id -Force } catch { }
}
