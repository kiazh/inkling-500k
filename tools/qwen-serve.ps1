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
    [int]$Ctx = 250000,
    [int]$Port = 8099,
    [string]$Model = '',
    [int]$Ub = 256,
    [int]$Batch = 1024,
    [string]$CtK = '',
    [string]$CtV = '',
    [int]$Threads = 8,
    [int]$MoeCacheMib = 3584,
    # Optional LoRA adapter, applied at full strength via --lora (e.g. SC117 P3
    # abliteration on the stock UD-IQ1_S default). --lora-scaled is avoided:
    # its FNAME:SCALE parser breaks on Windows drive-letter paths.
    [string]$Lora = '',
    # 0 = profile default: 8 layers for the IQ2-era cache path, 15 for -Frugal (the measured
    # sub-8,500 point at 250K with -ub 256)
    [int]$Ncmoe = 0,
    [string]$SlotSavePath = '',
    [int]$CtxCheckpoints = 4,
    [string]$SpecType = 'draft-mtp',
    [int]$SpecDraftMax = 4,
    [ValidateRange(1, 2048)][int]$SpecDraftUb = 16,
    [int]$MaxPredict = 0,
    [string]$ReasoningEffort = 'off',
    [switch]$NoSpec = $false,
    [switch]$NoMoeCache,
    [switch]$Verbose,
    [string]$Bind = '127.0.0.1',
    [string]$ApiKey = '',
    [switch]$NoAdaptCtx = $false,
    [switch]$LowVram = $false,
    # Frugal: keep a few layers of experts in host RAM so a 250K window fits a card whose desktop
    # already holds ~1 GiB. Measured at 250K: ~135 MiB saved and ~2.5 tok/s of code throughput lost
    # per layer, with the KV and the speculation still on the GPU.
    [switch]$Frugal = $false,
    # Max: moe-cache 4000 profile (measured 8,415 MiB, 92.5 tok/s code). For hosting: bind it to a
    # LAN/Tailscale address with -Bind/-ApiKey and drive it from another machine.
    [switch]$Max = $false,
    # Lite: moe-cache profile under 7,500 MiB (measured 7,492 MiB, 69.8 tok/s code, 49.4 prose).
    # For when this desktop (e.g. Steam Remote) needs the VRAM.
    [switch]$Lite = $false,
    # Test knob only: the Vulkan build reads GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM (note VIDMEM).
    # This launcher previously set a misspelled name, so host-visible was enabled in every
    # measured run; leaving it unset reproduces those numbers.
    [switch]$NoHostVisible = $false,
    # Return the exact planned argv (key redacted) and child-only environment without touching a server or disk.
    [switch]$ConfigOnly,
    # An isolated checkout can use an installed binary without sharing its logs or slots.
    [string]$ServerExe = ''
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
# Prefer the llama-fuse build (sigmaSd qwen4exp Vulkan fusions + attn_mix + pinning port,
# measured +20-26% vs the build-tree binary 2026-12-12); fall back to the build tree.
$fuseExe = Join-Path (Split-Path $root -Parent) 'llama-fuse\build-vulkan\bin\llama-server.exe'
$srv = if ($ServerExe) { $ServerExe } elseif (Test-Path $fuseExe) { $fuseExe } else { Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe' }
$childEnv = @{}
# Static expert pinning for moe-cache (measured +6-11% decode, gate-clean):
# top-48 experts/layer by measured decode usage, never evicted. See tools/moe-pin.txt.
$pinFile = Join-Path $PSScriptRoot 'moe-pin.txt'
if (Test-Path -LiteralPath $pinFile) { $childEnv['GGML_MOE_CACHE_PIN'] = $pinFile }
$emitCheckpoints = $true

if (-not $ConfigOnly -and -not (Test-Path -LiteralPath $srv)) { throw "missing $srv - build it with tools\build-qwen4-llama.ps1" }

if ($Model -eq '') {
    # Default model (2026-12-11): STOCK Unsloth UD-IQ1_S + SC117 P3 rank-2
    # abliteration LoRA at runtime. Head-to-head vs former huihui default
    # (same shard sizes/types): palindrome greedy 4/4 (huihui 0/4), temp0.2
    # 4/6 (huihui ~1/6), gate 7/8+8/8 (huihui 8/8 once), gate-mean 77.0 vs
    # 79.5 tok/s, sustained from-scratch 65.8 vs 59-61. Surgical L8-33
    # benign-preserving edit vs huihui crude L3-31. See docs/autonomous-log.md.
    $p = 'E:\models-ablit\stock\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'
    $Model = $p
    if ($Lora -eq '') { $Lora = 'E:\models-ablit\stock\Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf' }
}
if (-not $ConfigOnly -and (-not $Model -or -not (Test-Path -LiteralPath $Model))) { throw "no model found (default E:\models-ablit\stock UD-IQ1_S shard 1)" }
if (-not $ConfigOnly -and $Lora -ne '' -and -not (Test-Path -LiteralPath $Lora)) { throw "no LoRA adapter found at $Lora" }

$isPruned = $Model -match 'pruned'

$modeCount = @($Frugal, $Max, $Lite) | Where-Object { $_ } | Measure-Object | Select-Object -ExpandProperty Count
if ($modeCount -gt 1) { throw "pass only one of -Frugal (7,999 MiB), -Max (8,415 MiB, fastest) or -Lite (7,422 MiB, sub-7.5k consistent)" }

# $Ub already defaults to 256. Never overwrite a caller who is comparing microbatch sizes.
if ($Ub -lt 1 -or $Batch -lt $Ub -or $CtxCheckpoints -lt 0 -or $SpecDraftMax -lt 0) { throw "require 1 <= Ub <= Batch, CtxCheckpoints >= 0 and SpecDraftMax >= 0" }

# profile default for the offloaded-layer count: 8 for the IQ2-era expert-cache path, 14 for -Frugal
$NcmoeResolved = if ($Ncmoe -gt 0) { $Ncmoe } elseif ($Frugal) { 15 } else { 8 }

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

# Do not stop someone else's server or evict its slot; a second instance risks spilling the GPU.
if (-not $ConfigOnly -and (Get-Process -Name llama-server -ErrorAction SilentlyContinue)) {
    throw 'A llama-server is already running. It was left untouched; arrange a maintenance window before starting another.'
}

# Context adaptation. The model needs ~9.5 GiB at 250K on a 10,224 MiB card, so the window that
# actually fits depends on what else the desktop is using. Asking --fit to solve this does not
# work: it aborts when -ngl is set explicitly, which we need. So measure the free VRAM ourselves
# and shrink the window to what fits, rather than letting the experts spill and decode halve.
#
# Constants measured on this box for the 208-expert model at -ub 256:
#   Vulkan0 model buffer 7215 MiB, compute 276, recurrent state 63, MTP draft cache ~226,
#   KV 1717.39 MiB at 250000 tokens = 0.0068696 MiB per token.
if (-not $NoAdaptCtx -and $Model -match 'norm208') {
    try {
        $c = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue
        if ($c) {
            $used = ($c.CounterSamples | Measure-Object CookedValue -Sum).Sum / 1MB
            $free = [int](10224 - $used)
            $fixed = 7215 + 276 + 63 + 200
            if ($SpecType -ne 'none') { $fixed += 226 }
            if ($Frugal -or $Max) {
                # moe-cache profile: measured footprint 7,999 MiB at 250K with a 3,584 MiB cache,
                # so the non-KV part is 7,999 - 1,717 = 6,282 MiB plus any cache size change.
                $cacheForFixed = if ($Max) { 4000 } else { $MoeCacheMib }
                $fixed = 6282 + ($cacheForFixed - 3584)
            } elseif ($Lite) {
                # moe-cache 3080 profile: measured footprint 7,492 MiB at 250K, non-KV 7,492 - 1,717
                $fixed = 5775
            }
            $kvPerTok = 1717.39 / 250000
            $maxCtx = [int][math]::Floor((($free - $fixed) / $kvPerTok) / 4096) * 4096
            if ($maxCtx -lt 32768) {
                Write-Host "adapt : only $free MiB free - close GPU apps or the window will be tiny" -ForegroundColor Yellow
            }
            if ($maxCtx -lt $Ctx) {
                Write-Host "adapt : ${free} MiB free -> ctx $maxCtx instead of $Ctx (close apps for more)" -ForegroundColor Yellow
                $Ctx = $maxCtx
            } else {
                Write-Host "adapt : ${free} MiB free, requested ctx $Ctx fits"
            }
        }
    } catch { Write-Host "adapt : could not read free VRAM, using $Ctx" -ForegroundColor Yellow }
}

$childEnv['GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM'] = if ($NoHostVisible) { '1' } else { $null }

$a = @('-m', $Model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '--fit', 'off',
    '-fa', 'on', '-ctk', $CtK, '-ctv', $CtV, '-np', '1', '-t', "$Threads",
    '-ub', "$Ub", '-b', "$Batch", '--host', $Bind, '--port', "$Port", '-c', "$Ctx", '--reasoning', 'off')
if ($Lora -ne '') { $a += @('--lora', $Lora); Write-Host "lora  : $Lora (full strength)" }

# Low-VRAM profile: move the KV cache into host RAM so the experts keep the card. Requires the
# Bantam patch that leaves the indexer and recurrent state on the GPU, otherwise the indexer scan
# runs from host and decode collapses (measured 3.9 tok/s without the patch).
# Measured at 250K: 9,271 MiB with KV in VRAM and 61-79 tok/s, versus 8,340 MiB with KV on host and
# 33 tok/s. The gather path is disabled because on Vulkan it runs dense either way and only costs
# VRAM for its buffers.
if ($LowVram) {
    $a = $a -replace 'per_layer_token_embd=CPU', 'per_layer_token_embd=CPU,token_embd=CPU'
    $a += @('-nkvo')
    $childEnv['LLAMA_NKVO_KEEP_GPU'] = 'rs,idx'
    $childEnv['LLAMA_QSA_GATHER']   = '0'
    # Measured: the draft cache alone costs 464 MiB at this window, and q4_0 on it buys back 90 MiB
    # for ~2 tok/s. Depth 2 beat depth 4 here (44-47 vs 42-48 with a wider spread).
    if ($SpecType -ne 'none') { $a += @('-ctkd', 'q4_0', '-ctvd', 'q4_0') }
    Write-Host 'vram  : low-VRAM profile - KV in host RAM, token_embd on CPU, q4 draft KV (measured 8,804 MiB at 250K: 47 tok/s prose, 56-63 code, 7/8)'
} else {
    $childEnv['LLAMA_NKVO_KEEP_GPU'] = $null
    $childEnv['LLAMA_QSA_GATHER'] = $null
}

# llama-server has no authentication. Since this box's Tailscale address is reachable from any
# device on the tailnet, require a shared secret whenever the bind address is not loopback;
# without one, anything on the tailnet could drive the GPU. The key is checked against the
# Authorization: Bearer header, which is what the OpenAI clients send anyway.
if ($ApiKey -ne '') { $a += @('--api-key', $ApiKey) }
elseif ($Bind -ne '127.0.0.1' -and $Bind -ne 'localhost') {
    throw "refusing to bind $Bind without -ApiKey; pass -ApiKey <secret> (any OpenAI client can send it)"
}

# Guardrails learned the hard way. With the default -n -1 (infinite) and reasoning_effort=high,
# one paragraph generated 17,762 tokens and was still going after 6 minutes.
#
# But a *fixed* small cap is equally wrong: at -n 1024 effort=high hits the ceiling mid-thought
# and returns an EMPTY answer (finish=length), which makes high look worse than low when the
# real problem is the budget. So the cap is derived from the effort level and can be overridden.
if ($MaxPredict -le 0) {
    $MaxPredict = switch ($ReasoningEffort) {
        'off'   { 1024 }
        'low'   { 2048 }
        'high'  { 4096 }
        'xhigh' { 8192 }
        default { 2048 }
    }
}
$a += @('-n', "$MaxPredict")

# Samplers, measured. unsloth recommends min_p=0.01 + presence_penalty=1.5 for these small
# quants, but on this box presence_penalty produced emoji spam and filler ("...vibe-check?
# Let us know 👋👋👋"), and min_p alone let long code answers collapse into repetition
# ("AnyDict, AnyDict, AnyDict..."). repeat_penalty is the knob that prevents the collapse
# without the weirdness, and it is what keeps extensive code generation coherent.
$a += @('--temp', '0.2', '--top-k', '40', '--top-p', '0.95', '--min-p', '0.05', '--repeat-penalty', '1.05')
# Cap requested temperature server-side: the web UI persists its own slider value and sends it
# on every request, which overrides the defaults above. At temp 1.0 MTP acceptance falls to
# ~48% (56 tok/s measured) vs ~88% at 0.2 (85 tok/s) on the same pass time.
$childEnv['LLAMA_CLAMP_TEMP'] = '0.2'
# Force thinking off by default: reasoning tokens draft poorly (acceptance ~20-40% vs
# ~85% on direct code answers) and dominate chat latency. An explicit
# reasoning_effort=xhigh request is honored as an opt-in (slower, sometimes worse).
$childEnv['LLAMA_FORCE_NO_THINKING'] = '1'
if ($ReasoningEffort -ne '') {
    # effort=off CONFLICTS with the template's default enable_thinking=true and returns HTTP
    # 500 ("Conflicting thinking settings"), so the pair has to be sent together.
    # Set via env var: Start-Process mangles the JSON quotes of --chat-template-kwargs on Windows.
    $kw = if ($ReasoningEffort -eq 'off') {
        '{"enable_thinking":false,"reasoning_effort":"off"}'
    } else {
        '{"reasoning_effort":"' + $ReasoningEffort + '"}'
    }
    $childEnv['LLAMA_ARG_CHAT_TEMPLATE_KWARGS'] = $kw
    Write-Host "effort: $ReasoningEffort  cap: $MaxPredict tokens per request"
}
if ($expertsOnCpu) {
    # Measured best at a 250K window on this card (tools/qwen-placement-ab.ps1):
    #   experts on CPU alone .............. 7.79 tok/s
    #   8 layers pinned in VRAM ........... 14.57
    #   hot-expert GPU cache 3584 MiB ..... 13.62
    #   both ............................. 16.28  <- this
    # Quality is unchanged: these are the same weights, just placed differently.
    $a += @('-ncmoe', "$NcmoeResolved")
    if (-not $NoMoeCache -and $MoeCacheMib -gt 0) {
        # Vulkan cannot allocate more than ~3.6 GiB in one buffer (llama.cpp #33817),
        # so 3584 is the useful ceiling here; larger values measured slower.
        $a += @('--moe-cache-mib', "$MoeCacheMib", '--moe-cache-cpu-share', '0')
    }
    Write-Host "experts: $NcmoeResolved layers in CPU RAM, rest VRAM, cache ${MoeCacheMib} MiB (expect ~15.6 tok/s @250K)"
} else {
    if ($Frugal -or $Max) {
        # Moe-cache profile (measured): pinned host experts + a hot-expert GPU cache, CPU share 0,
        # so every expert is computed on the GPU and misses are uploaded from pinned RAM. The draft
        # layer's experts stay on the GPU (without this the draft steps run MoE on the CPU).
        # Measured at 250,112 ctx: 7,999 MiB and 84.5 tok/s on code (cache 3,584, stream-K, 1xN);
        # cache 4,000 with the same flags measured 8,415 MiB and 92.5 tok/s.
        # Bit-exact 1xN IQ1_S kernel: 0 ULP vs stock, paired A/B +3.1%/+4.0%.
        $childEnv['GGML_IQ1S_1XN'] = '1'
        $childEnv['GGML_VK_FORCE_STREAM_K'] = '1'
        # Previously the unset profile omitted --ctx-checkpoints. Preserve that as-run baseline; explicit 0 and 4 differ.
        if (-not $PSBoundParameters.ContainsKey('CtxCheckpoints')) { $emitCheckpoints = $false }
        # Depth default (2026-12-11, stock+LoRA): Frugal d3 from-scratch 69.6 vs d6 65.8,
        # gate 8/8 at 77.6 mean (no copy regression). Max keeps d6 (92.5 copy-code proven).
        if (-not $PSBoundParameters.ContainsKey('SpecDraftMax')) { $SpecDraftMax = if ($Max) { 6 } else { 3 } }
        $cacheSize = if ($Max) { 4000 } else { $MoeCacheMib }
        $a += @('-ot', 'blk\.40\.ffn_(gate|up|down)_exps=Vulkan0',
            '--cpu-moe', '--moe-cache-mib', "$cacheSize", '--moe-cache-cpu-share', '0', '-lm', 'none', '--no-warmup')
        # The draft context sizes its KV from the target window, and without these flags it defaults
        # to f16: measured 610 MiB at 250K versus 171 MiB at q4_0, i.e. 439 MiB wasted.
        if ($SpecType -ne 'none') { $a += @('-ctkd', 'q4_0', '-ctvd', 'q4_0', '--spec-draft-n-ubatch', "$SpecDraftUb") }
        if ($Max) {
            Write-Host "experts: moe-cache ${cacheSize} MiB, pinned host experts, share 0, draft layer on GPU (Max profile; historical rates depend on model, prompt and desktop)"
        } else {
            Write-Host "experts: moe-cache ${cacheSize} MiB, pinned host experts, share 0, draft layer on GPU (Frugal profile; historical rates depend on model, prompt and desktop)"
        }
    } elseif ($Lite) {
        # Same moe-cache shape as Frugal with a 3,080 MiB cache: measured 7,492 MiB at 250,112 ctx,
        # 69.8 tok/s on code and 49.4 on prose, both while ~1,800 MiB overcommitted by Steam Remote.
        $childEnv['GGML_IQ1S_1XN'] = '1'
        $childEnv['GGML_VK_FORCE_STREAM_K'] = '1'
        if (-not $PSBoundParameters.ContainsKey('CtxCheckpoints')) { $emitCheckpoints = $false }
        if (-not $PSBoundParameters.ContainsKey('SpecDraftMax')) { $SpecDraftMax = 6 }
        $a += @('-ot', 'blk\.40\.ffn_(gate|up|down)_exps=Vulkan0',
            '--cpu-moe', '--moe-cache-mib', '3080', '--moe-cache-cpu-share', '0', '-lm', 'none', '--no-warmup')
        if ($SpecType -ne 'none') { $a += @('-ctkd', 'q4_0', '-ctvd', 'q4_0', '--spec-draft-n-ubatch', "$SpecDraftUb") }
        Write-Host "experts: moe-cache 3080 MiB, pinned host experts, share 0, draft layer on GPU (lite: measured 7,492 MiB, 69.8 tok/s code at 250K)"
    } else {
        Write-Host 'experts: GPU (IQ1_S: 6.89 GiB, fits alongside q4_0 KV at 250K)'
    }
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
if (-not $NoSpec) {
    $a += @('--spec-type', $SpecType, '--spec-draft-n-max', "$SpecDraftMax")
    Write-Host "spec  : $SpecType (draft max $SpecDraftMax)"
} elseif ($isPruned) {
    Write-Host 'spec  : off (MTP draft KV would push VRAM over the threshold on this model)'
}

# KV checkpointing, borrowed from the Inkling prefill-chain design: a 250K prefill costs
# ~40 min, so persist slot state instead of repeating it. --slot-save-path lets /slots
# save/restore the cache to disk; --ctx-checkpoints keeps intermediate states in RAM.
if ($SlotSavePath -eq '') { $SlotSavePath = Join-Path $root 'results\raw\qwen\slots' }
$a += @('--slot-save-path', $SlotSavePath)
if ($emitCheckpoints) { $a += @('--ctx-checkpoints', "$CtxCheckpoints") }
$ckptDisplay = if ($emitCheckpoints) { "$CtxCheckpoints" } else { 'server default' }
Write-Host "kv ckpt: $SlotSavePath (checkpoints=$ckptDisplay)"
if ($ConfigOnly) {
    [string[]]$preview = $a.Clone()
    $i = [Array]::IndexOf($preview, '--api-key')
    if ($i -ge 0) { $preview[$i + 1] = '[redacted]' }
    return [pscustomobject]@{ Executable = $srv; Argv = $preview; Environment = $childEnv }
}
New-Item -ItemType Directory -Force -Path $SlotSavePath | Out-Null

$log = Join-Path $root 'results\raw\qwen\serve.log'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $log) | Out-Null
# PowerShell 7.4+: apply these variables to the child only, not the invoking shell.
$p = Start-Process -FilePath $srv -ArgumentList $a -Environment $childEnv -PassThru -WindowStyle Hidden `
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

$propsHeaders = @{}
if ($ApiKey -ne '') { $propsHeaders['Authorization'] = "Bearer $ApiKey" }
$props = Invoke-RestMethod "http://127.0.0.1:$Port/props" -Headers $propsHeaders -TimeoutSec 20
Write-Host "ready : n_ctx = $($props.default_generation_settings.n_ctx)"
Write-Host ''
Write-Host "  chat UI : http://127.0.0.1:$Port"
Write-Host "  API     : http://127.0.0.1:$Port/v1/chat/completions"
Write-Host ''
Write-Host "This launcher started PID $($p.Id)."











