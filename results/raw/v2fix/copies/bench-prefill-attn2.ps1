# bench-prefill-attn2.ps1 - build and (optionally) run the prefill-attention
# old-vs-new benchmark.
#
#   prepare only, no GPU:   powershell -File scripts\bench-prefill-attn2.ps1
#   the one benchmarking command (needs the card):
#       powershell -File scripts\bench-prefill-attn2.ps1 -Run
#
# -Run refuses to start while any .gpu-owner-* marker exists in the repo root,
# unless -Force is given, so it cannot walk over the job that owns the GPU.
#
# It compiles every attn_prefill2 variant, validates the SPIR-V, builds the
# bench, runs the CPU-only self tests, and only then touches the device.

param(
    [switch]$Run,
    [switch]$Force,
    [string]$Shapes = "16k,128k",
    [int]$Reps = 3,
    [switch]$Sweep
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$eng = Join-Path $root "rust-engine"
$sh = Join-Path $eng "shaders"
$glslc = "C:\msys64\ucrt64\bin\glslc.exe"
$spirvval = "C:\msys64\ucrt64\bin\spirv-val.exe"

if (-not (Test-Path $glslc)) { throw "glslc not found: $glslc" }

# native tools write progress to stderr; run them without tripping EAP=Stop
function Invoke-Native {
    param([string]$Exe, [string[]]$Argv, [string]$Tag = "")
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $text = & $Exe @Argv 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($Tag) { $text | Where-Object { $_ -match "error|warning" } | ForEach-Object { Write-Host "  $Tag`: $_" } }
    return $code
}

$variants = @(
    @{ out = "attn_prefill2_q2d1";     defs = @("-DWG=256", "-DQPT=2", "-DBK=64",  "-DDEQ=1") },
    @{ out = "attn_prefill2_q2d1k2";   defs = @("-DWG=256", "-DQPT=2", "-DBK=64",  "-DDEQ=1", "-DKEYS2=1") },
    @{ out = "attn_prefill2_q2d0";     defs = @("-DWG=256", "-DQPT=2", "-DBK=64",  "-DDEQ=0") },
    @{ out = "attn_prefill2_q4d1";     defs = @("-DWG=256", "-DQPT=4", "-DBK=64",  "-DDEQ=1") },
    @{ out = "attn_prefill2_q4d1k2";   defs = @("-DWG=256", "-DQPT=4", "-DBK=64",  "-DDEQ=1", "-DKEYS2=1") },
    @{ out = "attn_prefill2_q4d0";     defs = @("-DWG=256", "-DQPT=4", "-DBK=64",  "-DDEQ=0") },
    @{ out = "attn_prefill2_q4d0s";    defs = @("-DWG=256", "-DQPT=4", "-DBK=64",  "-DDEQ=0", "-DBIAS_SERIAL=1") },
    @{ out = "attn_prefill2_q2d1b128"; defs = @("-DWG=256", "-DQPT=2", "-DBK=128", "-DDEQ=1") },
    @{ out = "attn_prefill2_q2d1ns";   defs = @("-DWG=256", "-DQPT=2", "-DBK=64",  "-DDEQ=1", "-DSPLIT=0") },
    @{ out = "attn_prefill2_q2d1vk2";  defs = @("-DWG=256", "-DQPT=2", "-DBK=64",  "-DDEQ=1", "-DVFOLD=1", "-DKEYS2=1") }
)

Write-Host "== shaders =="
foreach ($v in $variants) {
    $dst = Join-Path $sh ($v.out + ".spv")
    $code = Invoke-Native $glslc (@("--target-env=vulkan1.3", "-O") + @($v.defs) + @((Join-Path $sh "attn_prefill2.comp"), "-o", $dst)) $v.out
    if ($code -ne 0) { throw "glslc failed for $($v.out)" }
    if ((Invoke-Native $spirvval @($dst)) -ne 0) { throw "spirv-val failed for $($v.out)" }
    Write-Host ("  {0,-24} {1,7} bytes  val OK" -f $v.out, (Get-Item $dst).Length)
}

# the reference kernel must still be the build that produced run69
$tmp = Join-Path $env:TEMP "attn_prefill_64_check.spv"
if ((Invoke-Native $glslc @("--target-env=vulkan1.3", "-O", "-DWG=256", "-DQPT=4", (Join-Path $sh "attn_prefill.comp"), "-o", $tmp)) -ne 0) {
    throw "reference shader did not compile"
}
$h1 = (Get-FileHash $tmp -Algorithm SHA256).Hash
$h2 = (Get-FileHash (Join-Path $sh "attn_prefill_64.spv") -Algorithm SHA256).Hash
if ($h1 -ne $h2) {
    Write-Warning "attn_prefill_64.spv does not match a fresh -DWG=256 -DQPT=4 build; the reference has moved"
} else {
    Write-Host "  attn_prefill_64.spv reproduces from source (reference kernel is current)"
}

Write-Host "`n== build =="
Push-Location $eng
try {
    if ((Invoke-Native "cargo" @("build", "--release", "--bin", "prefill-attn2") "cargo") -ne 0) {
        throw "cargo build failed"
    }
    $exe = Join-Path $eng "target\release\prefill-attn2.exe"
    if (-not (Test-Path $exe)) { throw "bench binary missing: $exe" }

    Write-Host "`n== CPU self tests (no device) =="
    & $exe --cpu-selftest
    if ($LASTEXITCODE -ne 0) { throw "CPU self test failed" }
} finally {
    Pop-Location
}

if (-not $Run) {
    Write-Host "`nprepared. To benchmark on the card (one run, ~10-15 min):"
    Write-Host "  powershell -File scripts\bench-prefill-attn2.ps1 -Run"
    Write-Host "add -Shapes 16k,128k,475k for the production prefix, -Sweep for the parallelism sweep."
    return
}

$markers = Get-ChildItem -Path $root -Filter ".gpu-owner-*" -Force -ErrorAction SilentlyContinue
if ($markers -and -not $Force) {
    Write-Host "`nGPU ownership markers present:"
    $markers | ForEach-Object { Write-Host ("  " + $_.Name) }
    throw "refusing to run: another job owns the GPU. Re-run with -Force only when it is free."
}

$dir = Join-Path $root "results\raw\prefill-attn"
New-Item -ItemType Directory -Force $dir | Out-Null
$next = 1
Get-ChildItem $dir -Filter "run*.txt" | ForEach-Object {
    if ($_.BaseName -match '^run(\d+)$') { $next = [Math]::Max($next, [int]$Matches[1] + 1) }
}
$outFile = Join-Path $dir ("run{0}-v2.txt" -f $next)

Write-Host "`n== GPU benchmark -> $outFile =="
$argv = @("--shapes", $Shapes, "--reps", $Reps)
if ($Sweep) { $argv += "--sweep" }
& $exe @argv 2>&1 | Tee-Object -FilePath $outFile
if ($LASTEXITCODE -ne 0) { throw "benchmark failed (exit $LASTEXITCODE)" }
Write-Host "`nwrote $outFile"
