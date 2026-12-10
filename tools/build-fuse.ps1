# Build the sigmaSd qwen4exp Vulkan fusions in the isolated worktree.
#
# Why: llama.cpp issue #34187 reports +16% decode on this exact model (qwen4exp) and this exact
# backend (Vulkan) on RDNA3, with identical perplexity and a clean backend op test run. The four
# commits cherry-pick onto our base 7a7142b with zero conflicts:
#   bce06c725  qwen4exp: scale the hc down/inject views apart
#   7bbda91ce  vulkan: fused kernels for the hyper-connection mix
#   38b7d5d19  vulkan: write the delta-net state over its cache slot
#   a09fa0dae  vulkan: the delta-net prologue and output norm inside the scan shader
#
# Deliberately a separate worktree: the shipping tree keeps the Bantam patches (QSA gather, nkvo
# keep rs+idx) and stays untouched, so a failed fusion build cannot break the working server.
#
#   pwsh -File tools\build-fuse.ps1            # configure + build llama-server
#   pwsh -File tools\build-fuse.ps1 -Test      # also run the Vulkan backend op tests

param(
    [string]$Src = 'C:\Users\kiash\llama-fuse',
    [string]$Build = 'C:\Users\kiash\llama-fuse\build-vulkan',
    [int]$Jobs = 8,
    [switch]$Test
)

$ErrorActionPreference = 'Stop'
$ucrt = 'C:\msys64\ucrt64\bin'
$ucrtRoot = 'C:\msys64\ucrt64'
$cmakeRoot = 'C:\Users\kiash\AppData\Local\MachinaBuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake'
$cmake = Join-Path $cmakeRoot 'CMake\bin\cmake.exe'
$ninjaDir = Join-Path $cmakeRoot 'Ninja'
if (-not (Test-Path (Join-Path $ucrt 'glslc.exe'))) { throw "missing $ucrt\glslc.exe" }
if (-not (Test-Path $cmake)) { throw "missing cmake at $cmake" }
$env:PATH = "$(Split-Path $cmake);$ninjaDir;$ucrt;$env:PATH"
Write-Host "cmake : $cmake"
Write-Host "ninja : $ninjaDir"

if (-not (Test-Path (Join-Path $Src 'src\models\qwen4exp.cpp'))) { throw "no source tree at $Src" }

Write-Host "configure: $Build"
cmake -S $Src -B $Build -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    -DGGML_VULKAN=ON `
    -DGGML_NATIVE=ON `
    -DCMAKE_C_COMPILER="$ucrt\gcc.exe" `
    -DCMAKE_CXX_COMPILER="$ucrt\c++.exe" `
    -DVulkan_GLSLC_EXECUTABLE="$ucrt\glslc.exe" `
    -DVulkan_INCLUDE_DIR="$ucrtRoot\include" `
    -DVulkan_LIBRARY="$ucrtRoot\lib\libvulkan-1.dll.a" `
    -DVulkan_GLSLANG_VALIDATOR_EXECUTABLE="$ucrt\bin\glslangValidator.exe" 2>&1 | Select-Object -Last 6

Write-Host "build: llama-server -j $Jobs"
cmake --build $Build --target llama-server -j $Jobs 2>&1 | Select-Object -Last 12
if ($LASTEXITCODE -ne 0) { throw "build failed with $LASTEXITCODE" }

$exe = Join-Path $Build 'bin\llama-server.exe'
if (-not (Test-Path $exe)) { throw "no llama-server.exe produced" }
Write-Host ("built : {0} ({1:N1} MB)" -f $exe, ((Get-Item $exe).Length / 1MB))

if ($Test) {
    $t = Join-Path $Build 'bin\test-backend-ops.exe'
    if (Test-Path $t) {
        Write-Host 'test  : backend ops (vulkan)'
        & $t -b Vulkan0 2>&1 | Select-Object -Last 6
    } else {
        Write-Host 'test  : test-backend-ops not built (add -DLLAMA_BUILD_TESTS=ON)'
    }
}
