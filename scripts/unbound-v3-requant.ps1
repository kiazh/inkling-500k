# unbound-v3-requant.ps1 - build the <=8.4 GB Unbound v3 500K requant.
#
# CPU/disk only. llama-quantize has no GPU path and this script never runs
# inference.
#
#   powershell -NoProfile -File scripts/unbound-v3-requant.ps1
#   powershell -NoProfile -File scripts/unbound-v3-requant.ps1 -DryRunOnly
#
# Pipeline:
#   1. fetch Q8_0 source + official ggml-org imatrix (resumable, waits for any
#      competing curl)
#   2. inventory the source GGUF
#   3. generate an exact per-tensor type rule for all tensors
#   4. dry-run to get the true quantized payload size; if IQ2_XS gate/up does
#      not fit, regenerate with IQ2_XXS and dry-run again
#   5. quantize to <output>.part, then rename
#   6. verify names/dims/order/types/metadata/size against the source
#
# The down experts are Q2_0, not IQ2_XS: ne[0]=1152 is not divisible by the
# 256-element block of IQ2_XS/IQ2_XXS/IQ2_S. Q2_0 is 2.25 bpw, block 64, and
# already used by the base IQ2_XXS model, so the engine has the kernel.

param(
    [string]$Models = (Join-Path $PSScriptRoot '..\models'),
    [string]$Source = '',
    [string]$Output = '',
    [string]$Imatrix = '',
    [string]$Quantize = '',
    [string]$Base = '',
    [double]$MaxGB = 8.4,
    [int]$Threads = 4,
    [int]$MaxBufferMiB = 1024,
    [bool]$TrimWorkingSet = $true,
    [switch]$DryRunOnly,
    [switch]$SkipFetch
)

$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$Models = [IO.Path]::GetFullPath($Models)
$work = Join-Path $root 'results\unbound-v3'
$logs = Join-Path $root 'logs'
New-Item -ItemType Directory -Force -Path $work, $logs | Out-Null

if (-not $Source)  { $Source  = Join-Path $Models 'Inkling-2-Mini-Unbound-v3-Q8_0.gguf' }
if (-not $Output)  { $Output  = Join-Path $Models 'Inkling-2-Mini-Unbound-v3-IQ2_XS-500K.gguf' }
if (-not $Imatrix) { $Imatrix = Join-Path $Models 'imatrix-Inkling-2-Mini.gguf' }
if (-not $Base)    { $Base    = Join-Path $Models 'Inkling-2-Mini-UD-IQ2_XXS.gguf' }
if (-not $Quantize) {
    # CPU-only sandbox: hardlink the b12810 binaries without ggml-vulkan.dll.
    # llama-quantize never needs the GPU; this guarantees it cannot even
    # enumerate a Vulkan device while the M6 run owns the card.
    $srcDir = Join-Path $root 'build\b12810-vulkan'
    $cpuDir = Join-Path $root 'build\b12810-cpu-quant'
    if (-not (Test-Path $cpuDir)) {
        New-Item -ItemType Directory -Force $cpuDir | Out-Null
        Get-ChildItem $srcDir -File | Where-Object { $_.Name -notlike '*vulkan*' } |
            ForEach-Object {
                $t = Join-Path $cpuDir $_.Name
                if (-not (Test-Path $t)) { New-Item -ItemType HardLink -Path $t -Target $_.FullName | Out-Null }
            }
    }
    $Quantize = Join-Path $cpuDir 'llama-quantize.exe'
    if (-not (Test-Path $Quantize)) {
        $Quantize = (Get-ChildItem (Join-Path $root 'build') -Recurse -Filter llama-quantize.exe |
                     Select-Object -First 1).FullName
    }
}
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runLog = Join-Path $logs "unbound-requant-$stamp.log"

function Log([string]$m) {
    $line = "{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $runLog -Value $line
}

Log "source   $Source"
Log "output   $Output"
Log "imatrix  $Imatrix"
Log "quantize $Quantize"

if (-not $SkipFetch) {
    & (Join-Path $PSScriptRoot 'unbound-v3-fetch.ps1') -Models $Models
    if ($LASTEXITCODE -ne 0) { throw "fetch failed ($LASTEXITCODE)" }
}
foreach ($f in @($Source, $Imatrix)) {
    if (-not (Test-Path $f)) { throw "missing $f" }
}

# --- 2. inventory -----------------------------------------------------------
$invJson = Join-Path $work 'unbound-v3-source-inventory.json'
Log 'inventory source'
& python (Join-Path $PSScriptRoot 'gguf_inventory.py') $Source --no-kv --json $invJson |
    Tee-Object -FilePath $runLog -Append | Out-Null

# --- 3. rules + projection --------------------------------------------------
Log 'generate tensor-type rules (gate/up IQ2_XS, down Q2_0)'
& python (Join-Path $PSScriptRoot 'unbound_v3_rules.py') $invJson --out-dir $work `
    --expert-type iq2_xs --down-type q2_0 --max-gb $MaxGB |
    Tee-Object -FilePath $runLog -Append | Out-Null
if ($LASTEXITCODE -ne 0) { throw "rules generation failed ($LASTEXITCODE)" }
$rules = Join-Path $work 'unbound-v3-tensor-types.txt'
$plan  = Join-Path $work 'unbound-v3-quant-plan.json'

function Invoke-DryRun([string]$ruleFile) {
    $eap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $out = & $Quantize --dry-run --allow-requantize --imatrix $Imatrix `
        --max-buffer-size $MaxBufferMiB --tensor-type-file $ruleFile `
        --override-kv "general.name=str:Inkling-2-Mini-Unbound-v3-IQ2_XS-500K" `
        $Source IQ2_XS $Threads 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $eap
    $out | Tee-Object -FilePath $runLog -Append | Out-Null
    if ($code -ne 0) { throw "dry-run failed ($code)" }
    $m = [regex]::Match(($out -join "`n"), 'quant size\s*=\s*([0-9.]+)\s*MiB')
    if (-not $m.Success) { throw 'could not parse dry-run quant size' }
    return [double]$m.Groups[1].Value
}

Log 'dry-run IQ2_XS gate/up'
$payloadMiB = Invoke-DryRun $rules
$header = (Get-Content $plan -Raw | ConvertFrom-Json).header_bytes_estimate
$projected = [int64]($payloadMiB * 1MB) + [int64]$header
Log ("dry-run payload {0:N2} MiB; projected file {1:N0} bytes = {2:N4} GB" -f `
     $payloadMiB, $projected, ($projected / 1e9))

if (($projected / 1e9) -gt $MaxGB) {
    Log "IQ2_XS does not fit $MaxGB GB; falling back to IQ2_XXS gate/up"
    & python (Join-Path $PSScriptRoot 'unbound_v3_rules.py') $invJson --out-dir $work `
        --expert-type iq2_xxs --down-type q2_0 --max-gb $MaxGB |
        Tee-Object -FilePath $runLog -Append | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "IQ2_XXS rules generation failed ($LASTEXITCODE)" }
    $payloadMiB = Invoke-DryRun $rules
    $projected = [int64]($payloadMiB * 1MB) + [int64]$header
    Log ("IQ2_XXS payload {0:N2} MiB; projected file {1:N0} bytes = {2:N4} GB" -f `
         $payloadMiB, $projected, ($projected / 1e9))
    if (($projected / 1e9) -gt $MaxGB) { throw "even IQ2_XXS exceeds $MaxGB GB" }
}
if ($DryRunOnly) { Log 'dry-run only; stopping'; exit 0 }

# --- 4. memory guard + quantize --------------------------------------------
$os = Get-CimInstance Win32_OperatingSystem
$freeGB = $os.FreePhysicalMemory / 1MB
if ($freeGB -lt 2.5) { throw ("only {0:N2} GB free RAM; need >=2.5 GB for a 1 GiB buffer" -f $freeGB) }
$part = "$Output.part"
if (Test-Path $part) { Log "resuming over existing $part (quantize restarts from zero)" }
Log ("quantize start: {0:N2} GB free RAM, {1} threads, {2} MiB buffer" -f $freeGB, $Threads, $MaxBufferMiB)
$sw = [Diagnostics.Stopwatch]::StartNew()
$trimProc = $null
if ($TrimWorkingSet) {
    # Windows counts the mmap'd 27.8 GB source in the working set. Trim it so
    # the 16 GB box does not run out of free RAM while the GPU run is active.
    $trimProc = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList `
        "-NoProfile -ExecutionPolicy Bypass -File `"$PSScriptRoot\trim-ws.ps1`" -ProcessName llama-quantize"
}
$eap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & $Quantize --allow-requantize --imatrix $Imatrix --max-buffer-size $MaxBufferMiB `
        --tensor-type-file $rules `
        --override-kv "general.name=str:Inkling-2-Mini-Unbound-v3-IQ2_XS-500K" `
        $Source $part IQ2_XS $Threads 2>&1 |
        Tee-Object -FilePath $runLog -Append | Out-Null
    $code = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $eap
    if ($trimProc -and -not $trimProc.HasExited) {
        Stop-Process -Id $trimProc.Id -Force -ErrorAction SilentlyContinue
    }
}
$sw.Stop()
if ($code -ne 0) { throw "llama-quantize failed ($code)" }
Log ("quantize done in {0:N1} min" -f $sw.Elapsed.TotalMinutes)
if (-not (Test-Path $part)) { throw "quantize produced no $part" }
Move-Item -Force $part $Output
Log ("output {0:N0} bytes" -f (Get-Item $Output).Length)

# --- 5. verify --------------------------------------------------------------
Log 'verify'
& python (Join-Path $PSScriptRoot 'unbound_v3_verify.py') $Source $Output `
    --plan $plan --base $Base --expect-tensors 704 --max-gb $MaxGB `
    --json (Join-Path $work 'unbound-v3-verify.json') |
    Tee-Object -FilePath $runLog -Append | Out-Null
$verifyExit = $LASTEXITCODE
Log "verify exit $verifyExit; log $runLog"
if ($verifyExit -ne 0) { throw "verification failed ($verifyExit)" }
