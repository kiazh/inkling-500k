# chunked-prefill.ps1: 16K-token chunked prefill runner with checkpoint/resume.
#
# One engine process per 16K chunk. After every successful chunk the engine
# writes an append-only KV + conv-history delta (slot 0 canonical; slots 1..N-1
# are I/O replicas). A device loss or crash loses at most the current chunk;
# the next invocation resumes at the first chunk whose slot-0 delta is valid.
#
# This is a prefill prototype, not an end-to-end decode run. No 40/50 claim.
#
# Examples:
#   .\scripts\chunked-prefill.ps1 -DryRun
#   .\scripts\chunked-prefill.ps1 -Test32K
#   .\scripts\chunked-prefill.ps1 -Test64K -Slots 24
#   .\scripts\chunked-prefill.ps1 -TotalTokens 500000 -Slots 4
#
# The script refuses to launch a GPU job while another llama/prefill/vk-bench
# process is running. Use -AllowBusyGpu only when that process is known idle.

[CmdletBinding()]
param(
    [string]$Tag = 'chunked-500k',
    [int]$TotalTokens = 500000,
    [int]$ChunkTokens = 16384,
    [int]$Slots = 4,
    [string]$PromptFile = 'fixtures\prompt-500k.txt',
    [string]$TokenIdsFile = '',
    [string]$CheckpointDir = '',
    [string]$Model = 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
    [string]$Engine = 'rust-engine\target\release\prefill-chunk.exe',
    [string]$Tokenizer = 'build\b12810-vulkan\llama-tokenize.exe',
    [int]$MaxRetries = 2,
    [int]$RetryDelaySeconds = 5,
    [int]$ChunkTimeoutMinutes = 30,
    [switch]$DryRun,
    [switch]$Restart,
    [switch]$NoTokenize,
    [switch]$AllowShortPrompt,
    [switch]$AllowBusyGpu,
    [switch]$Test32K,
    [switch]$Test64K
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

if ($Test32K -and $Test64K) { throw '-Test32K and -Test64K are mutually exclusive' }
if ($Test32K) {
    $TotalTokens = 32768
    if (-not $PSBoundParameters.ContainsKey('PromptFile')) { $PromptFile = 'fixtures\prompt-32k.txt' }
    if (-not $PSBoundParameters.ContainsKey('Tag')) { $Tag = 'chunked-32k' }
}
if ($Test64K) {
    $TotalTokens = 65536
    if (-not $PSBoundParameters.ContainsKey('PromptFile')) { $PromptFile = 'fixtures\prompt-64k.txt' }
    if (-not $PSBoundParameters.ContainsKey('Tag')) { $Tag = 'chunked-64k' }
}
if ($ChunkTokens -lt 1 -or $ChunkTokens -gt 16384) { throw '-ChunkTokens must be 1..16384' }
if ($TotalTokens -lt 1) { throw '-TotalTokens must be positive' }
if ($Slots -lt 1 -or $Slots -gt 24) { throw '-Slots must be 1..24' }
if ($MaxRetries -lt 0) { throw '-MaxRetries must be >= 0' }
if ($ChunkTimeoutMinutes -lt 1) { throw '-ChunkTimeoutMinutes must be >= 1' }

function Resolve-RepoPath([string]$P) {
    if ([string]::IsNullOrWhiteSpace($P)) { return '' }
    if ([IO.Path]::IsPathRooted($P)) { return [IO.Path]::GetFullPath($P) }
    return [IO.Path]::GetFullPath((Join-Path $root $P))
}

$modelPath = Resolve-RepoPath $Model
$enginePath = Resolve-RepoPath $Engine
$promptPath = Resolve-RepoPath $PromptFile
$tokenizerPath = Resolve-RepoPath $Tokenizer
$explicitIds = Resolve-RepoPath $TokenIdsFile
if ($CheckpointDir -eq '') { $CheckpointDir = "results\raw\$Tag\checkpoints" }
$ckptDir = Resolve-RepoPath $CheckpointDir
$logDir = Resolve-RepoPath "results\raw\$Tag"
$engineLogDir = Join-Path $logDir 'engine'
$manifestPath = Join-Path $ckptDir 'manifest.json'
$metricsJsonPath = Join-Path $logDir 'metrics.json'
$metricsCsvPath = Join-Path $logDir 'metrics.csv'
$runLogPath = Join-Path $logDir 'run.log'

function Write-Log([string]$Message) {
    $line = '{0} {1}' -f (Get-Date).ToString('o'), $Message
    Write-Host $Message
    if (-not $DryRun -and (Test-Path $logDir)) {
        Add-Content -Path $runLogPath -Value $line
    }
}

function Format-MB([double]$Bytes) { return $Bytes / 1e6 }

function Get-GpuOwners {
    $pat = '(?i)(llama|prefill|vk-bench|layer-seq|layer-test|graph48|attn-q2|attn-shared)'
    $owners = @()
    try {
        $owners = @(Get-CimInstance Win32_Process -ErrorAction Stop |
            Where-Object { $_.ProcessId -ne $PID -and $_.Name -match $pat } |
            ForEach-Object {
                [pscustomobject]@{
                    pid = [int]$_.ProcessId
                    name = [string]$_.Name
                    cmd = [string]$_.CommandLine
                }
            })
    } catch {
        $owners = @(Get-Process -ErrorAction SilentlyContinue |
            Where-Object { $_.Id -ne $PID -and $_.ProcessName -match $pat } |
            ForEach-Object {
                [pscustomobject]@{ pid = $_.Id; name = $_.ProcessName; cmd = '' }
            })
    }
    return $owners
}

function Quote-Arg([string]$S) {
    if ($S -match '[\s"]') {
        return '"' + ($S -replace '"', '\"') + '"'
    }
    return $S
}

function Read-DeltaHeader([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $fs = $null
    try {
        $fs = [IO.File]::OpenRead($Path)
        $h = New-Object byte[] 64
        $read = $fs.Read($h, 0, 64)
        if ($read -lt 64) { return $null }
    } catch {
        return $null
    } finally {
        if ($fs) { $fs.Dispose() }
    }
    $magic = [Text.Encoding]::ASCII.GetString($h, 0, 8)
    if ($magic -ne "INKPD01`0") { return $null }
    return [pscustomobject]@{
        Q0 = [BitConverter]::ToUInt32($h, 8)
        N = [BitConverter]::ToUInt32($h, 12)
        MaxKeys = [BitConverter]::ToUInt32($h, 16)
        PayloadLen = [BitConverter]::ToUInt64($h, 24)
        Hash = [BitConverter]::ToUInt64($h, 32)
    }
}

function Test-DeltaFile([string]$Path, [int]$Q0, [int]$N) {
    $h = Read-DeltaHeader $Path
    if ($null -eq $h) { return $false }
    if ([int]$h.Q0 -ne $Q0 -or [int]$h.N -ne $N) { return $false }
    $len = (Get-Item -LiteralPath $Path).Length
    if ($len -ne (64 + [int64]$h.PayloadLen)) { return $false }
    return $true
}

function Test-AllSlots([int]$Q0) {
    $ref = -1L
    for ($s = 0; $s -lt $Slots; $s++) {
        $p = Join-Path $ckptDir ('chunk-{0:D8}-slot{1}.bin' -f $Q0, $s)
        if (-not (Test-Path -LiteralPath $p)) { return $false }
        $len = (Get-Item -LiteralPath $p).Length
        if ($s -eq 0) { $ref = $len }
        elseif ($len -ne $ref) { return $false }
    }
    return $true
}

function Get-SlotBytes([int]$Q0) {
    $sum = 0L
    for ($s = 0; $s -lt $Slots; $s++) {
        $p = Join-Path $ckptDir ('chunk-{0:D8}-slot{1}.bin' -f $Q0, $s)
        if (Test-Path -LiteralPath $p) { $sum += (Get-Item -LiteralPath $p).Length }
    }
    return $sum
}

function Ensure-Directory([string]$Path) {
    if (-not $DryRun) {
        New-Item -ItemType Directory -Force -Path $Path | Out-Null
    }
}

function Initialize-TokenIds {
    param([string]$IdsPath, [string]$Prompt, [int]$Want, [bool]$Dry)

    $path = $IdsPath
    if ($path -eq '') { $path = Join-Path $logDir 'tokens.u32' }

    if ($IdsPath -ne '' -and -not (Test-Path -LiteralPath $path)) {
        throw "token ids file not found: $path"
    }

    if (Test-Path -LiteralPath $path) {
        $len = (Get-Item -LiteralPath $path).Length
        if (($len % 4) -ne 0) { throw "token id file $path is not a multiple of 4 bytes" }
        return [pscustomobject]@{
            Path = $path
            Count = [int]($len / 4)
            Source = 'file'
            Pending = $false
        }
    }

    if ($Dry) {
        return [pscustomobject]@{
            Path = $path
            Count = $Want
            Source = 'pending'
            Pending = $true
        }
    }

    if ($NoTokenize) {
        Write-Log 'tokenizer disabled by -NoTokenize; engine will use synthetic ids 1000+pos'
        return [pscustomobject]@{
            Path = ''
            Count = $Want
            Source = 'synthetic'
            Pending = $false
        }
    }

    if (-not (Test-Path -LiteralPath $tokenizerPath)) { throw "tokenizer not found: $tokenizerPath" }
    if (-not (Test-Path -LiteralPath $Prompt)) { throw "prompt not found: $Prompt" }

    Ensure-Directory $logDir
    $tokErr = Join-Path $logDir 'tokenize.err.log'
    Write-Log "tokenizing $Prompt with $tokenizerPath (CPU-only)"
    $tokOut = & $tokenizerPath -m $modelPath -f $Prompt --ids --no-bos --no-op-offload 2> $tokErr
    if ($LASTEXITCODE -ne 0) {
        $tail = ''
        if (Test-Path -LiteralPath $tokErr) { $tail = (Get-Content -LiteralPath $tokErr -Tail 10 | Out-String) }
        throw "llama-tokenize failed with exit $LASTEXITCODE`n$tail"
    }
    $text = ($tokOut | Out-String).Trim()
    $i0 = $text.IndexOf('[')
    $i1 = $text.LastIndexOf(']')
    if ($i0 -lt 0 -or $i1 -le $i0) { throw 'llama-tokenize did not return a token-id list' }
    $listText = $text.Substring($i0, $i1 - $i0 + 1)
    try {
        $parsed = $listText | ConvertFrom-Json
    } catch {
        throw "could not parse token ids: $($_.Exception.Message)"
    }
    [int[]]$ids = @($parsed)
    if ($ids.Count -eq 0) { throw 'tokenizer returned zero tokens' }
    $take = [Math]::Min($ids.Count, $Want)
    $bytes = New-Object byte[] ($take * 4)
    [Buffer]::BlockCopy($ids, 0, $bytes, 0, $take * 4)
    [IO.File]::WriteAllBytes($path, $bytes)
    Write-Log "token ids: $($ids.Count) available, wrote $take to $path"
    return [pscustomobject]@{
        Path = $path
        Count = $ids.Count
        Source = 'tokenizer'
        Pending = $false
    }
}

# ---------------------------------------------------------------- preflight

if (-not (Test-Path -LiteralPath $enginePath)) { throw "engine not found: $enginePath (cargo build --release --bin prefill-chunk)" }
if (-not (Test-Path -LiteralPath $modelPath)) { throw "model not found: $modelPath" }
if ($explicitIds -eq '' -and -not $NoTokenize -and -not (Test-Path -LiteralPath $promptPath)) {
    throw "prompt not found: $promptPath (or pass -TokenIdsFile / -NoTokenize)"
}

$owners = @(Get-GpuOwners)
$gpuBusy = $owners.Count -gt 0

Write-Host ''
Write-Host '== chunked prefill =='
Write-Host "root        = $root"
Write-Host "tag         = $Tag"
Write-Host "model       = $modelPath"
Write-Host "engine      = $enginePath"
Write-Host "prompt      = $promptPath"
Write-Host "checkpoints = $ckptDir"
Write-Host "logs        = $logDir"
Write-Host "chunk       = $ChunkTokens tokens"
Write-Host "slots       = $Slots"
Write-Host "dry_run     = $($DryRun.IsPresent)"
Write-Host ''

if ($gpuBusy) {
    Write-Host 'gpu_owner_check=busy'
    foreach ($o in $owners) {
        Write-Host ("  pid={0} name={1} cmd={2}" -f $o.pid, $o.name, $o.cmd)
    }
    if (-not $DryRun -and -not $AllowBusyGpu) {
        Write-Host 'ABORT: another llama/prefill/vk-bench process owns the GPU.'
        Write-Host '       Wait for it to exit or pass -AllowBusyGpu if it is known idle.'
        exit 3
    }
    Write-Host '  (dry run: no GPU work launched; a real run would abort)'
} else {
    Write-Host 'gpu_owner_check=idle'
}

$tokenInfo = Initialize-TokenIds -IdsPath $explicitIds -Prompt $promptPath -Want $TotalTokens -Dry $DryRun.IsPresent

if (-not $tokenInfo.Pending -and $tokenInfo.Count -lt $TotalTokens) {
    if ($AllowShortPrompt) {
        Write-Log "prompt has only $($tokenInfo.Count) tokens; -AllowShortPrompt lowers TotalTokens from $TotalTokens"
        $TotalTokens = $tokenInfo.Count
    } else {
        throw "token input has $($tokenInfo.Count) tokens, need $TotalTokens (use -AllowShortPrompt to accept a shorter prompt)"
    }
}
if ($tokenInfo.Pending) {
    Write-Log "token ids pending: first real run will tokenize $promptPath"
} elseif ($tokenInfo.Count -gt $TotalTokens) {
    Write-Log "token input has $($tokenInfo.Count) tokens; using the first $TotalTokens"
}
if ($TotalTokens -lt 1) { throw 'token input is empty' }

# ---------------------------------------------------------------- plan

$nChunks = [int][Math]::Ceiling($TotalTokens / [double]$ChunkTokens)
$chunks = @()
for ($i = 0; $i -lt $nChunks; $i++) {
    $pos = $i * $ChunkTokens
    $n = [Math]::Min($ChunkTokens, $TotalTokens - $pos)
    # K+V new keys: 8 kv heads * n * 160 bytes. Histories: 2*3*1024*4 + 3*2304*4.
    $payload = 2 * 8 * $n * 80 + 2 * 3 * 1024 * 4 + 3 * 2304 * 4
    $slotBytes = 64 + $payload
    $chunks += [pscustomobject]@{
        index = $i
        pos = $pos
        n_tokens = $n
        slot_bytes = $slotBytes
        total_bytes = $slotBytes * $Slots
        file = ('chunk-{0:D8}-slot0.bin' -f $pos)
    }
}
$planCkptBytes = 0L
foreach ($c in $chunks) { $planCkptBytes += $c.total_bytes }

# ---------------------------------------------------------------- existing manifest / resume

$manifest = $null
$configChanged = $false
if (Test-Path -LiteralPath $manifestPath) {
    try {
        $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
        if ([int]$manifest.total_tokens -ne $TotalTokens -or
            [int]$manifest.chunk_tokens -ne $ChunkTokens -or
            [int]$manifest.slots -ne $Slots) {
            $configChanged = $true
        }
    } catch {
        $configChanged = $true
    }
}

$existing = @{}
if ($manifest -and -not $configChanged) {
    foreach ($c in @($manifest.chunks)) {
        if ($null -ne $c) { $existing[[int]$c.index] = $c }
    }
}

$resume = 0
$discard = @()
if (-not $configChanged -and -not $Restart -and (Test-Path -LiteralPath $ckptDir)) {
    for ($i = 0; $i -lt $nChunks; $i++) {
        $c = $chunks[$i]
        $p = Join-Path $ckptDir $c.file
        if ((Test-DeltaFile -Path $p -Q0 $c.pos -N $c.n_tokens) -and (Test-AllSlots -Q0 $c.pos)) {
            $resume = $i + 1
        } else {
            break
        }
    }
}

$discardReason = ''
if ($Restart) { $discardReason = 'restart' }
elseif ($configChanged) { $discardReason = 'configuration changed' }

if ($discardReason -ne '' -and (Test-Path -LiteralPath $ckptDir)) {
    $discard = @(Get-ChildItem -LiteralPath $ckptDir -Filter 'chunk-*.bin' -File -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty FullName)
    $discard += @(Get-ChildItem -LiteralPath $ckptDir -Filter 'chunk-*.bin.tmp' -File -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty FullName)
    $resume = 0
} elseif ($resume -lt $nChunks) {
    for ($i = $resume; $i -lt $nChunks; $i++) {
        $c = $chunks[$i]
        $stale = @(Get-ChildItem -LiteralPath $ckptDir -Filter ('chunk-{0:D8}-slot*.bin*' -f $c.pos) -File -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty FullName)
        if ($stale.Count -gt 0) { $discard += $stale }
    }
}

$records = @()
for ($i = 0; $i -lt $nChunks; $i++) {
    $c = $chunks[$i]
    $rec = $null
    if ($existing.ContainsKey($i)) { $rec = $existing[$i] }

    if ($i -lt $resume) {
        if ($null -eq $rec -or $rec.status -ne 'complete') {
            $slotBytes = Get-SlotBytes -Q0 $c.pos
            $rec = [pscustomobject]@{
                index = $i
                pos = $c.pos
                n_tokens = $c.n_tokens
                status = 'complete'
                recovered = $true
                attempts = 0
                wall_s = 0.0
                gpu_ms = 0.0
                tokens_per_s = 0.0
                checkpoint_slot_bytes = $slotBytes
                checkpoint_total_bytes = $slotBytes
                engine_json = ''
                failure_class = ''
                failure = ''
                started_at = ''
                finished_at = ''
            }
        }
    } else {
        if ($null -eq $rec) {
            $rec = [pscustomobject]@{
                index = $i
                pos = $c.pos
                n_tokens = $c.n_tokens
                status = 'pending'
                recovered = $false
                attempts = 0
                wall_s = 0.0
                gpu_ms = 0.0
                tokens_per_s = 0.0
                checkpoint_slot_bytes = 0
                checkpoint_total_bytes = 0
                engine_json = ''
                failure_class = ''
                failure = ''
                started_at = ''
                finished_at = ''
            }
        } else {
            $rec.status = 'pending'
        }
    }
    $records += $rec
}

function Get-Summary {
    $done = @($records | Where-Object { $_.status -eq 'complete' })
    $tokens = 0L
    $wall = 0.0
    $ckptBytes = 0L
    $retries = 0
    foreach ($r in $done) {
        $tokens += [int64]$r.n_tokens
        $wall += [double]$r.wall_s
        $ckptBytes += [int64]$r.checkpoint_total_bytes
    }
    foreach ($r in $records) {
        $retries += [Math]::Max(0, [int]$r.attempts - 1)
    }
    $failed = @($records | Where-Object { $_.status -eq 'failed' })
    $firstIncomplete = @($records | Where-Object { $_.status -ne 'complete' } | Select-Object -First 1)
    $tokS = 0.0
    if ($wall -gt 0) { $tokS = $tokens / $wall }
    $failurePoint = ''
    $resumeChunk = $records.Count
    $resumeToken = $TotalTokens
    foreach ($r in $records) {
        if ($r.status -ne 'complete') {
            $resumeChunk = [int]$r.index
            $resumeToken = [int]$r.pos
            break
        }
    }
    if ($firstIncomplete.Count -gt 0) {
        $f = $firstIncomplete[0]
        $failurePoint = ('chunk {0} pos {1} n {2}' -f $f.index, $f.pos, $f.n_tokens)
    }
    return [pscustomobject]@{
        status = $(if ($done.Count -eq $records.Count) { 'complete' } elseif ($failed.Count -gt 0) { 'failed' } else { 'incomplete' })
        completed_chunks = $done.Count
        total_chunks = $records.Count
        tokens_done = $tokens
        tokens_planned = $TotalTokens
        wall_s = [Math]::Round($wall, 3)
        tokens_per_s = [Math]::Round($tokS, 3)
        checkpoint_bytes = $ckptBytes
        checkpoint_mb = [Math]::Round((Format-MB $ckptBytes), 2)
        retries = $retries
        failure_point = $failurePoint
        resume_from_chunk = $resumeChunk
        resume_from_token = $resumeToken
    }
}

function Save-Manifest {
    if ($DryRun) { return }
    Ensure-Directory $ckptDir
    $summary = Get-Summary
    $now = (Get-Date).ToString('o')
    $created = $now
    if ($null -ne $script:manifest -and $null -ne $script:manifest.created_at) {
        $created = [string]$script:manifest.created_at
    }
    $script:manifest = [ordered]@{
        schema = 'inkling-chunked-prefill/1'
        tag = $Tag
        created_at = $created
        updated_at = $now
        mode = 'chunk'
        model = $modelPath
        engine = $enginePath
        prompt = $promptPath
        token_ids = $tokenInfo.Path
        total_tokens = $TotalTokens
        chunk_tokens = $ChunkTokens
        slots = $Slots
        checkpoint_dir = $ckptDir
        chunks = $records
        summary = $summary
    }
    $json = $script:manifest | ConvertTo-Json -Depth 12
    $tmp = "$manifestPath.tmp"
    [IO.File]::WriteAllText($tmp, $json, [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $tmp -Destination $manifestPath -Force
}

function Save-Metrics {
    if ($DryRun) { return }
    Ensure-Directory $logDir
    $summary = Get-Summary
    $json = $summary | ConvertTo-Json -Depth 8
    [IO.File]::WriteAllText($metricsJsonPath, $json, [Text.UTF8Encoding]::new($false))
    $csvRows = @()
    foreach ($r in $records) {
        $processTokS = 0.0
        if ([double]$r.wall_s -gt 0) { $processTokS = [Math]::Round([double]$r.n_tokens / [double]$r.wall_s, 3) }
        $csvRows += [pscustomobject]@{
            index = $r.index
            pos = $r.pos
            n_tokens = $r.n_tokens
            status = $r.status
            attempts = $r.attempts
            wall_s = $r.wall_s
            tokens_per_s = $r.tokens_per_s
            process_tokens_per_s = $processTokS
            checkpoint_slot_bytes = $r.checkpoint_slot_bytes
            checkpoint_total_bytes = $r.checkpoint_total_bytes
            recovered = $r.recovered
            failure_class = $r.failure_class
            failure = $r.failure
        }
    }
    $csvRows | Export-Csv -LiteralPath $metricsCsvPath -NoTypeInformation -Encoding UTF8
}

# ---------------------------------------------------------------- dry run

if ($DryRun) {
    Write-Host ''
    Write-Host '== planned chunks =='
    Write-Host ('{0,4} {1,8} {2,7} {3,12} {4,12} {5,8} {6}' -f 'idx', 'pos', 'n', 'slot MB', 'total MB', 'state', 'delta')
    foreach ($c in $chunks) {
        $state = if ($c.index -lt $resume) { 'done' } else { 'pending' }
        Write-Host ('{0,4} {1,8} {2,7} {3,12:F2} {4,12:F2} {5,8} {6}' -f
            $c.index, $c.pos, $c.n_tokens, (Format-MB $c.slot_bytes), (Format-MB $c.total_bytes), $state, $c.file)
    }
    Write-Host ''
    Write-Host ('chunks              = {0} ({1} x {2} + last {3})' -f $nChunks, ($nChunks - 1), $ChunkTokens, $chunks[-1].n_tokens)
    Write-Host ('checkpoint/chunk    = {0:F2} MB per slot, {1:F2} MB for {2} slots' -f (Format-MB $chunks[0].slot_bytes), (Format-MB $chunks[0].total_bytes), $Slots)
    Write-Host ('checkpoint total    = {0:F2} MB ({1:F2} GB) for {2} chunks' -f (Format-MB $planCkptBytes), ($planCkptBytes / 1e9), $nChunks)
    Write-Host ('resume_from         = chunk {0}, token {1}' -f $resume, $(if ($resume -lt $nChunks) { $chunks[$resume].pos } else { $TotalTokens }))
    Write-Host ('token_source        = {0} ({1} tokens{2})' -f $tokenInfo.Source, $tokenInfo.Count, $(if ($tokenInfo.Pending) { ', pending tokenization' } else { '' }))
    if ($discard.Count -gt 0) {
        Write-Host ('would_quarantine    = {0} stale files ({1})' -f $discard.Count, $discardReason)
    }
    $example = @($modelPath, '--pos', "$($chunks[0].pos)", '--n-tokens', "$($chunks[0].n_tokens)",
        '--max-keys', "$TotalTokens", '--slots', "$Slots", '--save', $ckptDir,
        '--json', (Join-Path $engineLogDir 'chunk-00000000.json'))
    if ($tokenInfo.Path -ne '') { $example += @('--tokens', $tokenInfo.Path) }
    Write-Host ''
    Write-Host 'example engine command:'
    Write-Host ('  {0} {1}' -f $enginePath, (($example | ForEach-Object { Quote-Arg $_ }) -join ' '))
    Write-Host ''
    Write-Host ('dry_run=ok  gpu_busy={0}  would_abort={1}' -f $gpuBusy, ($gpuBusy -and -not $AllowBusyGpu))
    Write-Host 'no GPU work launched, no checkpoint or manifest written'
    exit 0
}

# ---------------------------------------------------------------- real run

if ($discard.Count -gt 0) {
    $staleDir = Join-Path $ckptDir ('stale\' + (Get-Date).ToString('yyyyMMdd-HHmmss'))
    Ensure-Directory $staleDir
    foreach ($p in $discard) {
        if (Test-Path -LiteralPath $p) {
            Move-Item -LiteralPath $p -Destination $staleDir -Force
        }
    }
    Write-Log "quarantined $($discard.Count) stale checkpoint files to $staleDir ($discardReason)"
}

Ensure-Directory $ckptDir
Ensure-Directory $logDir
Ensure-Directory $engineLogDir

Write-Log "run start: chunks=$nChunks chunk_tokens=$ChunkTokens slots=$Slots total_tokens=$TotalTokens resume=$resume retries=$MaxRetries"
Save-Manifest
Save-Metrics

function Invoke-EngineChunk {
    param([int]$Index, [int]$Pos, [int]$N, [int]$Attempt)

    $stem = 'chunk-{0:D8}-attempt{1}' -f $Pos, $Attempt
    $outLog = Join-Path $engineLogDir "$stem.out.log"
    $errLog = Join-Path $engineLogDir "$stem.err.log"
    $json = Join-Path $engineLogDir "$stem.json"
    foreach ($p in @($outLog, $errLog, $json)) {
        if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force }
    }

    $engineArgs = @(
        $modelPath,
        '--pos', "$Pos",
        '--n-tokens', "$N",
        '--max-keys', "$TotalTokens",
        '--slots', "$Slots",
        '--save', $ckptDir,
        '--json', $json
    )
    if ($Pos -gt 0) { $engineArgs += @('--load', $ckptDir) }
    if ($tokenInfo.Path -ne '') { $engineArgs += @('--tokens', $tokenInfo.Path) }

    $argLine = ($engineArgs | ForEach-Object { Quote-Arg $_ }) -join ' '
    Write-Log ("chunk {0} pos {1} n {2} attempt {3}: {4} {5}" -f $Index, $Pos, $N, $Attempt, $enginePath, $argLine)

    $sw = [Diagnostics.Stopwatch]::StartNew()
    $proc = Start-Process -FilePath $enginePath -ArgumentList $argLine -NoNewWindow -PassThru `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog
    $timedOut = $false
    $deadline = (Get-Date).AddMinutes($ChunkTimeoutMinutes)
    while (-not $proc.HasExited) {
        Start-Sleep -Seconds 2
        if ((Get-Date) -gt $deadline) {
            $timedOut = $true
            try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch { }
            break
        }
    }
    if (-not $timedOut) {
        try { $proc.WaitForExit() } catch { }
        $exitCode = [int]$proc.ExitCode
    } else {
        $exitCode = -1
    }
    $sw.Stop()

    return [pscustomobject]@{
        ExitCode = $exitCode
        WallS = $sw.Elapsed.TotalSeconds
        TimedOut = $timedOut
        OutLog = $outLog
        ErrLog = $errLog
        Json = $json
        Args = $engineArgs
    }
}

function Get-FailureClass {
    param([int]$ExitCode, [string]$OutLog, [string]$ErrLog, [bool]$TimedOut)
    if ($TimedOut) { return 'timeout' }
    $text = ''
    if (Test-Path -LiteralPath $ErrLog) { $text += (Get-Content -LiteralPath $ErrLog -Raw -ErrorAction SilentlyContinue) }
    if (Test-Path -LiteralPath $OutLog) { $text += (Get-Content -LiteralPath $OutLog -Raw -ErrorAction SilentlyContinue) }
    if ($text -match '(?i)device.?lost|VK_ERROR_DEVICE_LOST|ErrorDeviceLost|TDR') { return 'device_lost' }
    if ($text -match '(?i)out of memory|OUT_OF_DEVICE_MEMORY|ErrorOutOfDeviceMemory') { return 'out_of_memory' }
    if ($text -match '(?i)hash mismatch|checkpoint gap|bad chunk delta|payload .* != expected') { return 'checkpoint_error' }
    if ($ExitCode -eq 0) { return '' }
    return "exit_$ExitCode"
}

$stop = $false
for ($i = $resume; $i -lt $records.Count -and -not $stop; $i++) {
    $rec = $records[$i]
    $c = $chunks[$i]
    $rec.status = 'running'
    $rec.started_at = (Get-Date).ToString('o')
    $rec.failure_class = ''
    $rec.failure = ''
    Save-Manifest

    $success = $false
    $lastClass = ''
    for ($attempt = 1; $attempt -le ($MaxRetries + 1); $attempt++) {
        $rec.attempts = [int]$rec.attempts + 1
        $r = Invoke-EngineChunk -Index $i -Pos $c.pos -N $c.n_tokens -Attempt $attempt
        $class = Get-FailureClass -ExitCode $r.ExitCode -OutLog $r.OutLog -ErrLog $r.ErrLog -TimedOut $r.TimedOut
        $verify = $false
        if ($r.ExitCode -eq 0) {
            $deltaPath = Join-Path $ckptDir $c.file
            $verify = Test-DeltaFile -Path $deltaPath -Q0 $c.pos -N $c.n_tokens
            if (-not $verify) { $class = 'checkpoint_verify' }
            elseif (-not (Test-AllSlots -Q0 $c.pos)) { $class = 'checkpoint_slots' }
            else {
                $success = $true
                $lastClass = ''
            }
        }

        if ($success) {
            $rec.status = 'complete'
            $rec.recovered = $false
            $rec.wall_s = [Math]::Round($r.WallS, 3)
            $rec.tokens_per_s = [Math]::Round($c.n_tokens / [Math]::Max($r.WallS, 1e-9), 3)
            $rec.engine_json = $r.Json
            $rec.checkpoint_slot_bytes = [int64]((Get-Item -LiteralPath (Join-Path $ckptDir $c.file)).Length)
            $rec.checkpoint_total_bytes = [int64](Get-SlotBytes -Q0 $c.pos)
            $rec.finished_at = (Get-Date).ToString('o')
            $rec.failure_class = ''
            $rec.failure = ''
            if (Test-Path -LiteralPath $r.Json) {
                try {
                    $ej = Get-Content -LiteralPath $r.Json -Raw | ConvertFrom-Json
                    $rec.gpu_ms = [double]$ej.layer_gpu_ms
                    $rec.tokens_per_s = [double]$ej.tokens_per_s
                } catch { }
            }
            Write-Log ("chunk {0} complete: {1:F1} s, {2:F1} tok/s, {3:F2} MB checkpoint, attempt {4}" -f
                $i, $r.WallS, $rec.tokens_per_s, (Format-MB $rec.checkpoint_total_bytes), $attempt)
            break
        }

        $lastClass = $class
        $rec.status = 'failed'
        $rec.failure_class = $class
        $rec.failure = ("attempt {0}: exit {1}, wall {2:F1}s{3}" -f $attempt, $r.ExitCode, $r.WallS, $(if ($r.TimedOut) { ' (timeout)' } else { '' }))
        $rec.engine_json = $r.Json
        Write-Log ("chunk {0} attempt {1} FAILED: class={2} exit={3} wall={4:F1}s logs={5}" -f
            $i, $attempt, $class, $r.ExitCode, $r.WallS, $r.ErrLog)
        Save-Manifest
        Save-Metrics
        if ($attempt -le $MaxRetries) {
            Write-Log ("retrying chunk {0} from checkpoint at token {1} after {2}s" -f $i, $c.pos, $RetryDelaySeconds)
            Start-Sleep -Seconds $RetryDelaySeconds
        }
    }

    if (-not $success) {
        $rec.status = 'failed'
        $rec.failure_class = $lastClass
        $rec.finished_at = (Get-Date).ToString('o')
        Write-Log ("STOP: failure point chunk {0} pos {1} n {2}; retries exhausted (last={3})" -f
            $i, $c.pos, $c.n_tokens, $lastClass)
        $stop = $true
    }
    Save-Manifest
    Save-Metrics
}

$summary = Get-Summary
Save-Manifest
Save-Metrics

Write-Host ''
Write-Host '== chunked prefill summary =='
Write-Host ('status         = {0}' -f $summary.status)
Write-Host ('chunks         = {0}/{1}' -f $summary.completed_chunks, $summary.total_chunks)
Write-Host ('tokens         = {0}/{1}' -f $summary.tokens_done, $summary.tokens_planned)
Write-Host ('wall_s         = {0:F1}' -f $summary.wall_s)
Write-Host ('tokens/s       = {0:F1}' -f $summary.tokens_per_s)
Write-Host ('checkpoint     = {0:F2} MB written' -f $summary.checkpoint_mb)
Write-Host ('retries        = {0}' -f $summary.retries)
Write-Host ('resume_from    = chunk {0} token {1}' -f $summary.resume_from_chunk, $summary.resume_from_token)
if ($summary.failure_point -ne '') { Write-Host ('failure_point  = {0}' -f $summary.failure_point) }
Write-Host "metrics        = $metricsJsonPath"
Write-Host "manifest       = $manifestPath"
Write-Host ''
Write-Host 'NOTE: one real global layer (blk.5), attention sublayer only; prefill prototype.'
Write-Host '      Slots 1..N-1 are I/O replicas. No end-to-end or 40/50 claim.'

if ($summary.status -eq 'complete') { exit 0 }
exit 4
