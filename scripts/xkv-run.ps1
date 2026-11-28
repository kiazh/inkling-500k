param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Fixture,
    [Parameter(Mandatory = $true)][string]$KvShare,
    [int]$Ctx = 4608,
    [int]$Ncmoe = 0,
    [double]$Temperature = 0.0,
    [double]$Temperature2 = 1.0,
    [int]$NPredict = 128,
    [int]$Port = 8110,
    [int]$TimeoutMinutes = 180,
    [string]$ServerExe = 'build\llama-b12810-xkv\build-vulkan\bin\llama-server.exe'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$serverExe = Join-Path $root $ServerExe
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$promptPath = Join-Path $root "fixtures\$Fixture"
$logDir = Join-Path $root "results\raw\cross-pass-kv\$Tag"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stdoutPath = Join-Path $logDir 'stdout.log'
$stderrPath = Join-Path $logDir 'stderr.log'
$ssePath = Join-Path $logDir 'sse.tsv'
$loadPath = Join-Path $logDir 'load.txt'
$donePath = Join-Path $logDir 'done.txt'
$textPath = Join-Path $logDir 'output.txt'
Remove-Item $donePath -ErrorAction SilentlyContinue

if (Get-Process -Name llama-server, llama-perplexity, llama-completion, vk-bench -ErrorAction SilentlyContinue) {
    throw 'another llama or vk-bench process is running; refusing to share the GPU'
}

$args = @(
    '-m', $model,
    '-c', "$Ctx", '-ngl', '99', '-fa', 'on',
    '-ctk', 'q4_0', '-ctv', 'q4_0',
    '-b', '2048', '-ub', '256',
    '--no-context-shift', '--jinja', '--metrics', '--slots',
    '--ctx-checkpoints', '0', '-np', '1',
    '--n-cpu-moe', "$Ncmoe",
    '-t', '8', '-tb', '8',
    '-lv', '4',
    '--host', '127.0.0.1', '--port', "$Port"
)

$args | Set-Content (Join-Path $logDir 'argv.txt')
@(
    "tag=$Tag",
    "fixture=$Fixture",
    "ctx=$Ctx",
    "kv_share=$KvShare",
    "temperature=$Temperature",
    "n_cpu_moe=$Ncmoe",
    "server=$ServerExe",
    "started=$((Get-Date).ToString('o'))"
) | Set-Content $loadPath

$env:INKLING_KV_SHARE = $KvShare
$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'
$srv = Start-Process $serverExe -ArgumentList $args -NoNewWindow -PassThru `
    -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
$srv.Id | Set-Content (Join-Path $logDir 'server.pid')

$swLoad = [Diagnostics.Stopwatch]::StartNew()
try {
    $ready = $false
    while (-not $ready -and $swLoad.Elapsed.TotalMinutes -lt 15) {
        Start-Sleep -Milliseconds 500
        if ($srv.HasExited) { throw 'server exited during load' }
        try {
            $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3
            if ($h.status -eq 'ok') { $ready = $true }
        } catch { }
    }
    if (-not $ready) { throw 'server did not become healthy' }
    "ready_s=$([math]::Round($swLoad.Elapsed.TotalSeconds, 2))" | Add-Content $loadPath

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
        temperature = $Temperature; top_k = 0; top_p = 1.0; min_p = 0.0
        seed = 42; stream = $true; cache_prompt = $false
        timings_per_token = $true; return_progress = $true; ignore_eos = $true
    } | ConvertTo-Json -Depth 5 -Compress

    $client = [Net.Http.HttpClient]::new()
    $client.Timeout = [TimeSpan]::FromMinutes($TimeoutMinutes)
    $req = [Net.Http.HttpRequestMessage]::new('POST', "http://127.0.0.1:$Port/completion")
    $req.Content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
    $swReq = [Diagnostics.Stopwatch]::StartNew()
    $resp = $client.SendAsync($req, [Net.Http.HttpCompletionOption]::ResponseHeadersRead).Result
    $reader = [IO.StreamReader]::new($resp.Content.ReadAsStreamAsync().Result)
    $writer = [IO.StreamWriter]::new($ssePath, $false, [Text.UTF8Encoding]::new($false))
    $writer.AutoFlush = $true
    $pieces = [Text.StringBuilder]::new()
    $lastJson = $null
    while (($line = $reader.ReadLine()) -ne $null) {
        if ($line.StartsWith('data: ')) {
            $payload = $line.Substring(6)
            $writer.WriteLine(('{0:F3}' -f $swReq.Elapsed.TotalSeconds) + "`t" + $payload)
            if ($payload -ne '[DONE]') {
                $obj = $payload | ConvertFrom-Json
                if ($obj.content) { [void]$pieces.Append($obj.content) }
                if ($obj.stop) { $lastJson = $obj }
            }
        }
    }
    $writer.Close()
    $text = $pieces.ToString()
    $text | Set-Content -Path $textPath -NoNewline

    if (-not $lastJson) { throw 'stream ended without final timings' }
    "request_s=$([math]::Round($swReq.Elapsed.TotalSeconds, 2))" | Add-Content $loadPath
    @(
        "status=complete",
        "cache_n=$($lastJson.timings.cache_n)",
        "prompt_n=$($lastJson.timings.prompt_n)",
        "prompt_s=$([math]::Round($lastJson.timings.prompt_ms / 1000, 2))",
        "prompt_tok_s=$([math]::Round($lastJson.timings.prompt_per_second, 2))",
        "predicted_n=$($lastJson.timings.predicted_n)",
        "decode_s=$([math]::Round($lastJson.timings.predicted_ms / 1000, 2))",
        "decode_tok_s=$([math]::Round($lastJson.timings.predicted_per_second, 2))",
        "truncated=$($lastJson.truncated)"
    ) | Set-Content $donePath

    if ($Temperature2 -ge 0) {
        $body2 = @{
            prompt = $tpl.prompt; n_predict = $NPredict
            temperature = $Temperature2; top_k = 0; top_p = 1.0; min_p = 0.0
            seed = 42; stream = $true; cache_prompt = $true
            timings_per_token = $true; return_progress = $true; ignore_eos = $true
        } | ConvertTo-Json -Depth 5 -Compress
        $req2 = [Net.Http.HttpRequestMessage]::new('POST', "http://127.0.0.1:$Port/completion")
        $req2.Content = [Net.Http.StringContent]::new($body2, [Text.Encoding]::UTF8, 'application/json')
        $swReq2 = [Diagnostics.Stopwatch]::StartNew()
        $resp2 = $client.SendAsync($req2, [Net.Http.HttpCompletionOption]::ResponseHeadersRead).Result
        $reader2 = [IO.StreamReader]::new($resp2.Content.ReadAsStreamAsync().Result)
        $writer2 = [IO.StreamWriter]::new((Join-Path $logDir 'sse2.tsv'), $false, [Text.UTF8Encoding]::new($false))
        $writer2.AutoFlush = $true
        $pieces2 = [Text.StringBuilder]::new()
        $lastJson2 = $null
        while (($line = $reader2.ReadLine()) -ne $null) {
            if ($line.StartsWith('data: ')) {
                $payload = $line.Substring(6)
                $writer2.WriteLine(('{0:F3}' -f $swReq2.Elapsed.TotalSeconds) + "`t" + $payload)
                if ($payload -ne '[DONE]') {
                    $obj = $payload | ConvertFrom-Json
                    if ($obj.content) { [void]$pieces2.Append($obj.content) }
                    if ($obj.stop) { $lastJson2 = $obj }
                }
            }
        }
        $writer2.Close()
        $pieces2.ToString() | Set-Content -Path (Join-Path $logDir 'output2.txt') -NoNewline
        if (-not $lastJson2) { throw 'second stream ended without final timings' }
        @(
            "t2_temperature=$Temperature2",
            "t2_cache_n=$($lastJson2.timings.cache_n)",
            "t2_prompt_n=$($lastJson2.timings.prompt_n)",
            "t2_prompt_s=$([math]::Round($lastJson2.timings.prompt_ms / 1000, 2))",
            "t2_decode_s=$([math]::Round($lastJson2.timings.predicted_ms / 1000, 2))",
            "t2_decode_tok_s=$([math]::Round($lastJson2.timings.predicted_per_second, 2))",
            "t2_predicted_n=$($lastJson2.timings.predicted_n)"
        ) | Add-Content $donePath
    }
} catch {
    @("status=failed", "error=$($_.Exception.Message)", "at=$((Get-Date).ToString('o'))") | Set-Content $donePath
} finally {
    try { Stop-Process -Id $srv.Id -Force } catch { }
}

Get-Content $donePath
