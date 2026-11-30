param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Fixture,
    [int]$Ctx = 196608,
    [int]$Ncmoe = 10,
    [int]$Batch = 2048,
    [int]$UBatch = 256,
    [int]$DumpLayer = 5,
    [int]$DumpMinKv = 2,
    [string]$Ctk = 'q4_0',
    [string]$Ctv = 'q4_0',
    [int]$Port = 8097,
    [int]$TimeoutMinutes = 120,
    [switch]$TokenizeOnly,
    [switch]$WaitGpu
)

# Attention Matching reference-query pass.
# Same 128K document as results/raw/sparse-128k-final, followed by a ~62K-token
# continuation. dumps q for every prefill ubatch (INKLING_ATTN_DUMP_QFULL) and
# K/V/bias/index once, on the ubatch whose last position is the end of the prompt.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$serverExe = Join-Path $root 'build\llama-b12810\build-vulkan\bin\llama-server.exe'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$promptPath = Join-Path $root "fixtures\$Fixture"
$logDir = Join-Path $root "results\raw\$Tag"
$dumpDir = Join-Path $logDir 'dump'
$endPosFile = Join-Path $logDir 'end_pos.txt'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
if (-not $TokenizeOnly) {
    if (Test-Path $dumpDir) { Remove-Item -Recurse -Force $dumpDir }
    New-Item -ItemType Directory -Force -Path $dumpDir | Out-Null
}
$stdoutPath = Join-Path $logDir 'stdout.log'
$stderrPath = Join-Path $logDir 'stderr.log'
$loadPath = Join-Path $logDir 'load.txt'
if (Test-Path $loadPath) { Remove-Item $loadPath }
if (Test-Path $endPosFile) { Remove-Item $endPosFile }

$serverArgs = @(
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
$env:INKLING_ATTN_DUMP_QFULL = '1'
$env:INKLING_ATTN_DUMP_END_POS_FILE = $endPosFile
Remove-Item Env:\INKLING_ATTN_DUMP_END_POS -ErrorAction SilentlyContinue
"tag=$Tag ctx=$Ctx n_cpu_moe=$Ncmoe b=$Batch ub=$UBatch dump_layer=$DumpLayer min_kv=$DumpMinKv kv=$Ctk`/$Ctv qfull=1" | Set-Content $loadPath

if ($WaitGpu) {
    $waitStart = Get-Date
    while (Get-Process -Name llama-server, vk-bench, llama-cli -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 10
        if (((Get-Date) - $waitStart).TotalMinutes -gt 120) { break }
    }
    "gpu_wait_s=$([math]::Round(((Get-Date) - $waitStart).TotalSeconds, 1))" | Add-Content $loadPath
}

$srv = Start-Process $serverExe -ArgumentList $serverArgs -NoNewWindow -PassThru `
    -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
$srv.Id | Set-Content (Join-Path $logDir 'server.pid')
"pid=$($srv.Id)" | Add-Content $loadPath

$sw = [Diagnostics.Stopwatch]::StartNew()
try {
    $ready = $false
    while (-not $ready -and $sw.Elapsed.TotalMinutes -lt 15) {
        Start-Sleep -Milliseconds 500
        if ($srv.HasExited) { throw 'server exited during load' }
        try {
            $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3
            if ($h.status -eq 'ok') { $ready = $true }
        } catch { }
    }
    if (-not $ready) { throw 'server did not become healthy' }
    "ready_s=$([math]::Round($sw.Elapsed.TotalSeconds, 2))" | Add-Content $loadPath

    $prompt = [string](Get-Content $promptPath -Raw)
    "prompt_chars=$($prompt.Length)" | Add-Content $loadPath
    $b1 = @{ messages = @(@{ role = 'user'; content = $prompt }) } | ConvertTo-Json -Depth 5 -Compress
    $tpl = Invoke-RestMethod "http://127.0.0.1:$Port/apply-template" -Method Post -ContentType 'application/json' -Body $b1 -TimeoutSec 1800
    $tplText = [string]$tpl.prompt
    "templated_chars=$($tplText.Length)" | Add-Content $loadPath
    $b2 = @{ content = $tplText; add_special = $false; parse_special = $true } | ConvertTo-Json -Compress
    $tok = Invoke-RestMethod "http://127.0.0.1:$Port/tokenize" -Method Post -ContentType 'application/json' -Body $b2 -TimeoutSec 1800
    $n = @($tok.tokens).Count
    "expected_tokens=$n" | Add-Content $loadPath
    ($n - 1) | Set-Content $endPosFile
    if ($TokenizeOnly) {
        $tok.tokens[0..7] -join ',' | Add-Content $loadPath
        throw 'tokenize-only'
    }

    $body = @{
        prompt = $tplText; n_predict = 1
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
    $last = -1
    while (-not (Test-Path $metaPath) -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 15
        $srv.Refresh()
        if ($srv.HasExited) { break }
        $qr = Join-Path $dumpDir "l$DumpLayer`_qrows.bin"
        if (Test-Path $qr) {
            $sz = (Get-Item $qr).Length
            if ($sz -ne $last) {
                $last = $sz
                "qrows_b=${sz} s=$([math]::Round($sw.Elapsed.TotalSeconds,1))" | Add-Content $loadPath
            }
        }
    }
    $ok = Test-Path $metaPath
    "dump_ok=$ok dump_s=$([math]::Round($sw.Elapsed.TotalSeconds, 1))" | Add-Content $loadPath
    $null = $respTask
} catch {
    if ($_.Exception.Message -ne 'tokenize-only') {
        "error=$($_.Exception.Message)" | Add-Content $loadPath
    }
} finally {
    try { Stop-Process -Id $srv.Id -Force } catch { }
}

Get-Content $loadPath | Select-Object -Last 15
