# Start Qwen4-35B-A3B as a local server you can actually use.
#
#   pwsh -File tools\qwen-serve.ps1                 # 250K context, default model
#   pwsh -File tools\qwen-serve.ps1 -Ctx 131072     # smaller window, more VRAM headroom
#
# Then open http://127.0.0.1:8099 for the built-in chat UI, or POST to
# http://127.0.0.1:8099/v1/chat/completions (OpenAI-compatible).
#
# These flags are the ones that were measured, not guessed:
#   -ngl 99                    all weights on the GPU, including the experts
#   -ot per_layer_token_embd=CPU
#                              that tensor is 11.00 GiB and is read by GET_ROWS at
#                              ~72 bytes/token, so it must stay a file-backed mapping
#   --fit off                  otherwise llama.cpp silently shrinks -c to fit VRAM and
#                              you get a fast number at a context you did not ask for
#   -ub 256 -b 1024            keeps each dispatch small; the larger default wedged the
#                              Vulkan device twice while prefilling long prompts
#   -fa on -ctk q4_0 -ctv q4_0 the KV budget: q8_0 needs 3.3 GiB at 250K, q4_0 1.85
param(
    [int]$Ctx = 262144,
    [int]$Port = 8099,
    [string]$Model = '',
    [int]$Ub = 256,
    [int]$Batch = 1024,
    [string]$CtK = 'q4_0',
    [string]$CtV = 'q4_0',
    [int]$Threads = 6,
    [switch]$Verbose
)
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'

if (-not (Test-Path $srv)) { throw "missing $srv - build it with tools\build-qwen4-llama.ps1" }

if ($Model -eq '') {
    # Prefer the highest-quality expert quant that still fits VRAM, best first.
    $candidates = @(
        'Qwen4-35B-A3B-iq1sexp.gguf',              # IQ1_S experts  ~6.0 GiB
        'Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'  # original; experts then live on CPU
    )
    foreach ($c in $candidates) {
        $p = Join-Path $root "models\qwen4\$c"
        if (Test-Path $p) { $Model = $p; break }
    }
}
if ($Model -eq '' -or -not (Test-Path $Model)) { throw "no model found in models\qwen4" }

$expertsOnCpu = $Model -notmatch 'iq1sexp|q1-0exp'
Write-Host "model : $Model"
Write-Host "ctx   : $Ctx"
Write-Host "kv    : $CtK / $CtV"

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 1
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'

$a = @('-m', $Model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '--fit', 'off',
    '-fa', 'on', '-ctk', $CtK, '-ctv', $CtV, '-np', '1', '-t', "$Threads",
    '-ub', "$Ub", '-b', "$Batch", '--host', '127.0.0.1', '--port', "$Port", '-c', "$Ctx")
if ($expertsOnCpu) {
    $a += @('-ot', 'exps=CPU')
    Write-Host 'experts: CPU (expect ~13 tok/s - this model has no VRAM-fitting expert quant)'
} else {
    Write-Host 'experts: GPU'
}
if ($Verbose) { $a += @('-v') }

$log = Join-Path $root 'results\raw\qwen\serve.log'
$p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
Write-Host "pid   : $($p.Id)  log: $log"

Write-Host -NoNewline 'loading'
$ok = $false
for ($i = 0; $i -lt 180; $i++) {
    Start-Sleep -Seconds 2
    if ($p.HasExited) { Write-Host ''; Write-Host "server exited code $($p.ExitCode)"; Get-Content "$log.err" -Tail 15; exit 1 }
    try { $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
    Write-Host -NoNewline '.'
}
Write-Host ''
if (-not $ok) { Write-Host 'did not become healthy'; exit 1 }

$props = Invoke-RestMethod "http://127.0.0.1:$Port/props" -TimeoutSec 20
Write-Host "ready : n_ctx = $($props.default_generation_settings.n_ctx)"
Write-Host ''
Write-Host "  chat UI : http://127.0.0.1:$Port"
Write-Host "  API     : http://127.0.0.1:$Port/v1/chat/completions"
Write-Host ''
Write-Host "Stop with:  Get-Process llama-server | Stop-Process"
