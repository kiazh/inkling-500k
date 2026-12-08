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
#   -fa on -ctk q4_0 -ctv q4_0 the KV budget: q8_0 needs 2.85 GiB at 250K, q4_0 1.4
#
# CONTEXT SIZE IS A SPEED CLIFF, not a smooth trade (measured, docs/qwen4-speed-status.md):
#   <= 73728   decode ~52 tok/s, prefill ~338 tok/s   <- interactive coding
#   >= 81920   decode ~26 tok/s, prefill ~65 tok/s    <- long documents
# Going from 98K to 262K is then free, so use either ~64K or the full 262K; 128K buys nothing.
# Default is 65536 so a plain `qwen-serve.ps1` is fast. Use -Ctx 262144 for big documents.
param(
    [int]$Ctx = 262144,
    [int]$Port = 8099,
    [string]$Model = '',
    [int]$Ub = 256,
    [int]$Batch = 1024,
    [string]$CtK = '',
    [string]$CtV = '',
    [int]$Threads = 6,
    [int]$MoeCacheMib = 3584,
    [int]$Ncmoe = 8,
    [string]$SlotSavePath = '',
    [int]$CtxCheckpoints = 4,
    [string]$SpecType = 'draft-mtp',
    [int]$SpecDraftMax = 2,
    [switch]$NoSpec,
    [switch]$NoMoeCache,
    [switch]$Verbose
)
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'

if (-not (Test-Path $srv)) { throw "missing $srv - build it with tools\build-qwen4-llama.ps1" }

if ($Model -eq '') {
    # Pruned-208 first: 5.94 GiB of experts is small enough that a 262144 window stays on the
    # fast branch - measured 53.1 tok/s at 250K with 8/10 quality, versus 26.0 for the unpruned
    # IQ1_S (9/10). That is 2x speed for one point of quality, and it makes the full window
    # usable interactively rather than only under 74K.
    $candidates = @(
        'Qwen4-35B-A3B-IQ1S-pruned208.gguf',
        'iq1s\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf',
        'Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
    )
    foreach ($c in $candidates) {
        $p = Join-Path $root "models\qwen4\$c"
        if (Test-Path $p) { $Model = $p; break }
    }
}
if ($Model -eq '' -or -not (Test-Path $Model)) { throw "no model found in models\qwen4" }

$isPruned = $Model -match 'pruned'

# IQ1_S / pruned / 1-bit builds keep their experts small enough to live on the GPU.
# The original IQ2_XXS does not (9.09 GiB), so it needs the cache + pinned-layer path.
$expertsOnCpu = $Model -notmatch 'IQ1_S|IQ1S|iq1sexp|q1-0exp'

# KV type is a measured trade, not a guess (tools/qwen-kv-ab.ps1):
#   f16 is ~33% faster per token than q8_0, but costs 5.4 GiB at 262144.
#   With experts in VRAM (IQ1_S, 6.89 GiB) only q4_0 fits at the long window.
if ($CtK -eq '') {
    if (-not $expertsOnCpu) { $CtK = 'q4_0' }
    elseif ($Ctx -gt 131072) { $CtK = 'q8_0' }
    else { $CtK = 'f16' }
}
if ($CtV -eq '') { $CtV = $CtK }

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
    # Measured best at a 250K window on this card (tools/qwen-placement-ab.ps1):
    #   experts on CPU alone .............. 7.79 tok/s
    #   8 layers pinned in VRAM ........... 14.57
    #   hot-expert GPU cache 3584 MiB ..... 13.62
    #   both ............................. 16.28  <- this
    # Quality is unchanged: these are the same weights, just placed differently.
    $a += @('-ncmoe', "$Ncmoe")
    if (-not $NoMoeCache -and $MoeCacheMib -gt 0) {
        # Vulkan cannot allocate more than ~3.6 GiB in one buffer (llama.cpp #33817),
        # so 3584 is the useful ceiling here; larger values measured slower.
        $a += @('--moe-cache-mib', "$MoeCacheMib", '--moe-cache-cpu-share', '0')
    }
    Write-Host "experts: $Ncmoe layers in CPU RAM, rest VRAM, cache ${MoeCacheMib} MiB (expect ~15.6 tok/s @250K)"
} else {
    Write-Host 'experts: GPU (IQ1_S: 6.89 GiB, fits alongside q4_0 KV at 250K)'
}
if ($Verbose) { $a += @('-v') }

# MTP speculative decoding. The model ships nextn heads and every Qwen4 GGUF includes them.
# Measured at a 262144 window on this box:
#   IQ1_S, no spec             26.6 tok/s
#   IQ1_S, draft-mtp depth 2   42.1 on copy-heavy text (big win, but 6.89 GiB of experts)
#   pruned208, no spec         53.1   <- default model, and MTP HURTS here
#   pruned208, depth 2         29.0 open / 40.6 copy
# On the pruned model the MTP draft KV cache (+0.49 GiB) pushes total footprint back over the
# VRAM threshold, so speculation is disabled for it rather than left on out of habit.
if (-not $NoSpec -and -not $isPruned) {
    $a += @('--spec-type', $SpecType, '--spec-draft-n-max', "$SpecDraftMax")
    Write-Host "spec  : $SpecType (draft max $SpecDraftMax)"
} elseif ($isPruned) {
    Write-Host 'spec  : off (MTP draft KV would push VRAM over the threshold on this model)'
}

# KV checkpointing, borrowed from the Inkling prefill-chain design: a 250K prefill costs
# ~40 min, so persist slot state instead of repeating it. --slot-save-path lets /slots
# save/restore the cache to disk; --ctx-checkpoints keeps intermediate states in RAM.
if ($SlotSavePath -eq '') { $SlotSavePath = Join-Path $root 'results\raw\qwen\slots' }
New-Item -ItemType Directory -Force -Path $SlotSavePath | Out-Null
$a += @('--slot-save-path', $SlotSavePath)
if ($CtxCheckpoints -gt 0) { $a += @('--ctx-checkpoints', "$CtxCheckpoints") }
Write-Host "kv ckpt: $SlotSavePath (checkpoints=$CtxCheckpoints)"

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
