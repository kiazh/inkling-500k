param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Fixture,
    [int]$Ctx = 500512,
    [int]$Ncmoe = 14,
    [int]$Threads = 8,
    [int]$ThreadsBatch = 8,
    [int]$UBatch = 256,
    [int]$NPredict = 256,
    [int]$DeadlineMinutes = 1800,
    [double]$StallMinutes = 15,
    [int]$PagefileGrowthMiB = 512,
    [int]$Port = 8091,
    [switch]$CacheRam0,
    [switch]$OtOuter,
    [string]$Server = 'build\b12810-vulkan\llama-server.exe',
    [string]$KvShare = ''
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$serverExe = Join-Path $root $Server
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
$heartbeatPath = Join-Path $logDir 'heartbeat.txt'
Remove-Item $donePath, $failedPath, $heartbeatPath -ErrorAction SilentlyContinue

function Write-Status([string]$path, [string[]]$lines) {
    $lines | Set-Content -Path $path
}

$pf0 = (Get-CimInstance Win32_PageFileUsage).CurrentUsage
$placement = if ($OtOuter) { 'ot-outer' } else { "ncmoe$Ncmoe" }
Write-Status $loadPath @("pf_before_MiB=$pf0", "tag=$Tag", "ctx=$Ctx", "placement=$placement", "kv_share=$KvShare", "cache_ram0=$($CacheRam0.IsPresent)", "threads=$Threads", "threads_batch=$ThreadsBatch", "ubatch=$UBatch")

$args = @(
    '-m', $model,
    '-c', "$Ctx", '-ngl', '99', '-fa', 'on',
    '-ctk', 'q4_0', '-ctv', 'q4_0',
    '-b', '2048', '-ub', "$UBatch",
    '--no-context-shift', '--jinja', '--metrics', '--slots',
    '--ctx-checkpoints', '0', '-np', '1',
    '-t', "$Threads", '-tb', "$ThreadsBatch",
    '-lv', '4',
    '--host', '127.0.0.1', '--port', "$Port"
)
if ($OtOuter) {
    # Keep the 3x-read core (6-17) on Vulkan0; offload 1x-read outer experts.
    $ot = 'blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
    $args += @('-ot', $ot)
} else {
    $args += @('--n-cpu-moe', "$Ncmoe")
}
if ($CacheRam0) { $args += @('--cache-ram', '0') }

$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'
if ($KvShare -ne '') { $env:INKLING_KV_SHARE = $KvShare }
$srv = Start-Process $serverExe -ArgumentList $args -NoNewWindow -PassThru `
    -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
$srv.Id | Set-Content (Join-Path $logDir 'server.pid')

$wd = Start-Job -FilePath (Join-Path $root 'scripts\watchdog.ps1') `
    -ArgumentList $srv.Id, $stderrPath, $StallMinutes, $DeadlineMinutes, $PagefileGrowthMiB, 15

$counters = @(
    '\Process(llama-server)\Working Set',
    '\Process(llama-server)\Private Bytes',
    '\Process(llama-server)\Page File Bytes',
    '\Process(llama-server)\Page File Bytes Peak',
    '\GPU Process Memory(*)\Dedicated Usage',
    '\GPU Adapter Memory(*)\Dedicated Usage',
    '\GPU Adapter Memory(*)\Shared Usage',
    '\Memory\Available Bytes',
    '\Memory\Committed Bytes',
    '\Memory\Pages Input/sec',
    '\Paging File(_Total)\% Usage'
)
$tpArgs = @($counters | ForEach-Object { '"' + $_ + '"' }) + @('-sc', '100000', '-si', '5', '-f', 'CSV', '-o', $countersPath)
$tp = Start-Process typeperf -ArgumentList $tpArgs -NoNewWindow -PassThru

$hb = Start-Job -ScriptBlock {
    param($ServerPid, $LogPath, $OutPath)
    while (Get-Process -Id $ServerPid -ErrorAction SilentlyContinue) {
        $line = (Get-Content $LogPath -Tail 300 -ErrorAction SilentlyContinue |
            Select-String 'prompt processing|total time|eval time' | Select-Object -Last 1)
        $text = if ($line) { $line.Line.Trim() } else { '' }
        @(
            "at=$((Get-Date).ToString('o'))",
            "pf_mib=$((Get-CimInstance Win32_PageFileUsage).CurrentUsage)",
            "free_mib=$([math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024))",
            "last=$text"
        ) | Set-Content -Path $OutPath
        Start-Sleep -Seconds 30
    }
} -ArgumentList $srv.Id, $stderrPath, $heartbeatPath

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
    $client.Timeout = [TimeSpan]::FromMinutes(2100)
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
    try { Stop-Process -Id $srv.Id -Force } catch { }
    try { Stop-Process -Id $tp.Id -Force } catch { }
    Stop-Job $wd -ErrorAction SilentlyContinue
    Remove-Job $wd -Force -ErrorAction SilentlyContinue
    Stop-Job $hb -ErrorAction SilentlyContinue
    Remove-Job $hb -Force -ErrorAction SilentlyContinue
}
