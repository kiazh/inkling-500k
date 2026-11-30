param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Fixture,
    [int]$Ctx = 8192,
    [int]$Ncmoe = 6,
    [int]$Batch = 2048,
    [int]$UBatch = 256,
    [int]$NPredict = 4,
    [int]$DumpLayer = 5,
    [int]$DumpMinKv = 2048,
    [string]$Ctk = 'q4_0',
    [string]$Ctv = 'q4_0',
    [switch]$PreludeOnly,
    [switch]$WaitGpu,
    [int]$Port = 8093,
    [int]$TimeoutMinutes = 180
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$serverExe = Join-Path $root 'build\llama-b12810\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$promptPath = Join-Path $root "fixtures\$Fixture"
$logDir = Join-Path $root "results\raw\$Tag"
$dumpDir = Join-Path $logDir 'dump'
New-Item -ItemType Directory -Force -Path $logDir, $dumpDir | Out-Null
$stdoutPath = Join-Path $logDir 'stdout.log'
$stderrPath = Join-Path $logDir 'stderr.log'
$loadPath = Join-Path $logDir 'load.txt'

$args = @(
    '-m', $model,
    '-c', "$Ctx", '-ngl', '99', '-fa', 'on',
    '-ctk', $Ctk, '-ctv', $Ctv,
    '-b', "$Batch", '-ub', "$UBatch",
    '--no-context-shift', '--jinja', '--metrics', '--slots',
    '--ctx-checkpoints', '0', '-np', '1',
    '--n-cpu-moe', "$Ncmoe",
    '-t', '8', '-tb', '8',
    '-lv', '4',
    '--host', '127.0.0.1', '--port', "$Port"
)

$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'
$env:INKLING_ATTN_DUMP = $dumpDir
$env:INKLING_ATTN_DUMP_LAYER = "$DumpLayer"
$env:INKLING_ATTN_DUMP_MIN_KV = "$DumpMinKv"
if ($PreludeOnly) { $env:INKLING_PRELUDE_ONLY = '1' } else { Remove-Item Env:\INKLING_PRELUDE_ONLY -ErrorAction SilentlyContinue }
"tag=$Tag ctx=$Ctx n_cpu_moe=$Ncmoe ubatch=$UBatch dump_layer=$DumpLayer kv=$Ctk`/$Ctv prelude_only=$($PreludeOnly.IsPresent)" | Set-Content $loadPath

if ($WaitGpu) {
    $waitStart = Get-Date
    while (Get-Process -Name llama-server, vk-bench -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 10
        if (((Get-Date) - $waitStart).TotalMinutes -gt 120) { break }
    }
    "gpu_wait_s=$([math]::Round(((Get-Date) - $waitStart).TotalSeconds, 1))" | Add-Content $loadPath
}

$srv = Start-Process $serverExe -ArgumentList $args -NoNewWindow -PassThru `
    -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
$srv.Id | Set-Content (Join-Path $logDir 'server.pid')
"pid=$($srv.Id)" | Add-Content $loadPath

$sw = [Diagnostics.Stopwatch]::StartNew()
try {
    $ready = $false
    while (-not $ready -and $sw.Elapsed.TotalMinutes -lt 10) {
        Start-Sleep -Milliseconds 500
        if ($srv.HasExited) { throw 'server exited during load' }
        try {
            $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3
            if ($h.status -eq 'ok') { $ready = $true }
        } catch { }
    }
    if (-not $ready) { throw 'server did not become healthy' }
    "ready_s=$([math]::Round($sw.Elapsed.TotalSeconds, 2))" | Add-Content $loadPath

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
    $client.Timeout = [TimeSpan]::FromMinutes($TimeoutMinutes)
    $req = [Net.Http.HttpRequestMessage]::new('POST', "http://127.0.0.1:$Port/completion")
    $req.Content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
    $respTask = $client.SendAsync($req, [Net.Http.HttpCompletionOption]::ResponseHeadersRead)

    $metaPath = Join-Path $dumpDir 'meta.txt'
    $deadline = (Get-Date).AddMinutes($TimeoutMinutes)
    while (-not (Test-Path $metaPath) -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
        $srv.Refresh()
        if ($srv.HasExited) { break }
    }
    $ok = Test-Path $metaPath
    "dump_ok=$ok dump_s=$([math]::Round($sw.Elapsed.TotalSeconds, 1))" | Add-Content $loadPath
    $null = $respTask
} catch {
    "error=$($_.Exception.Message)" | Add-Content $loadPath
} finally {
    try { Stop-Process -Id $srv.Id -Force } catch { }
}

Get-Content $loadPath
