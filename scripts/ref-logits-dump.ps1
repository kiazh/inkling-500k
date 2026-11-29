# Regenerate the llama.cpp ground-truth logits for the 512-token prefix.
#
#   pwsh -File scripts/ref-logits-dump.ps1
#
# CPU only. Uses the b12810 CPU build, never the Vulkan build.
# Optional: -SkipBuild to reuse the existing exe, -Threads N.

param(
    [int]$Threads = 12,
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$llamaDir  = Join-Path $repo 'build\llama-b12810'          # headers + source of the pinned build
$binDir    = Join-Path $repo 'build\b12810-cpu-quant'      # CPU-only binaries, version b12810
$outDir    = Join-Path $repo 'results\ref-logits'
$src       = Join-Path $repo 'scripts\ref-logits-dump.cpp'
$exe       = Join-Path $binDir 'ref-logits-dump.exe'
$idsFull   = Join-Path $repo 'fixtures\prompt-500k.ids'
$ids512    = Join-Path $outDir 'prompt-512.ids'
$model     = Join-Path $repo 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'

New-Item -ItemType Directory -Force $outDir | Out-Null

# 1. slice the 512-token prefix (raw int32 LE)
$bytes = [System.IO.File]::ReadAllBytes($idsFull)[0..(512*4-1)]
[System.IO.File]::WriteAllBytes($ids512, $bytes)
$sha = (Get-FileHash $ids512 -Algorithm SHA256).Hash.ToLower()
Write-Host "prompt-512.ids sha256=$sha"

# 2. build the dumper against the prebuilt DLLs (no llama.cpp rebuild)
if (-not $SkipBuild) {
    $gxx = 'C:\msys64\ucrt64\bin\g++.exe'
    & $gxx -O2 -std=c++17 -Wno-deprecated-declarations `
        -I (Join-Path $llamaDir 'include') -I (Join-Path $llamaDir 'ggml\include') `
        $src (Join-Path $binDir 'llama.dll') (Join-Path $binDir 'ggml.dll') `
        -o $exe
    if ($LASTEXITCODE -ne 0) { throw "g++ failed with $LASTEXITCODE" }
}

# 3. dump both attention paths
foreach ($tag in @('fa', 'nofa')) {
    $fa = if ($tag -eq 'fa') { 'auto' } else { 'off' }
    $prefix = Join-Path $outDir "llama-b12810-cpu-$tag"
    & $exe $model $ids512 512 $prefix $Threads $fa
    if ($LASTEXITCODE -ne 0) { throw "dump ($tag) failed with $LASTEXITCODE" }

    # 4. first 4096 logits as their own small file
    $raw = [System.IO.File]::ReadAllBytes("$prefix.logits.f32")[0..(4096*4-1)]
    [System.IO.File]::WriteAllBytes("$prefix.first4096.f32", $raw)
}

# 5. detokenized prefix for human reading
python (Join-Path $repo 'scripts\detok_inkling.py') --ids $ids512 --n 512 --out (Join-Path $outDir 'prompt-512.txt') | Out-Null

# 6. FA vs noFA comparison + sanity gates (writes fa-vs-nofa.txt, exits non-zero on a broken dump)
python (Join-Path $repo 'scripts\ref-logits-compare.py') $outDir
if ($LASTEXITCODE -ne 0) { throw "sanity gate failed" }

Write-Host "wrote $outDir"
Get-ChildItem $outDir | Select-Object Name, Length | Format-Table -AutoSize
