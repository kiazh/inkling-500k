# Run the 16K QA gate against one model, then score it.
# Same prompt format and same questions for every model, so scores are comparable.
param(
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$Tag,
    [int]$Ctx = 16384,
    [int]$Ub = 256,
    [int]$Batch = 1024,
    [string]$CtK = 'q4_0',
    [string]$CtV = 'q4_0',
    [int]$PadTokens = 0,
    [switch]$ExpertsOnCpu
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$log = Join-Path $root 'results\raw\qwen\qa-run.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

Get-Process llama-bench,llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 3
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'

$a = @('-m', $Model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '--fit', 'off',
    '-fa', 'on', '-ctk', $CtK, '-ctv', $CtV, '-np', '1', '-t', '6',
    '-ub', "$Ub", '-b', "$Batch", '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx")
if ($ExpertsOnCpu) { $a += @('-ot', 'exps=CPU') }

Note "QA $Tag : $Model"
$p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root "results\raw\qwen\qa-server-$Tag.log") `
    -RedirectStandardError (Join-Path $root "results\raw\qwen\qa-server-$Tag.log.err")
$ok = $false
for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep -Seconds 2
    if ($p.HasExited) { break }
    try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
}
if (-not $ok) {
    Note "  server failed to start"
    Get-Content (Join-Path $root "results\raw\qwen\qa-server-$Tag.log.err") -Tail 12 | ForEach-Object { Note "  | $_" }
    exit 1
}
Note '  server ready'

& (Join-Path $root '.venv-scraper\Scripts\python.exe') (Join-Path $root 'tools\qwen-qa.py') --tag $Tag --pad-tokens $PadTokens 2>&1 |
    ForEach-Object { Note "  $($_.ToString())" }

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

$answers = Join-Path $root "results/raw/qwen/qa-$Tag.tsv"
if (Test-Path $answers) {
    $score = & (Join-Path $root '.venv-scraper\Scripts\python.exe') (Join-Path $root 'scripts\qa-groundtruth.py') `
        --fixture (Join-Path $root 'fixtures\qa-gt16k.json') --answers $answers --json 2>&1
    $score | Out-File (Join-Path $root "results/raw/qwen/qa-$Tag.json") -Encoding utf8
    Note ("  SCORE " + ($score | Select-Object -Last 1))
}
Note "DONE $Tag"

